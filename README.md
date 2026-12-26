# Patent Agent

Monorepo for a research-oriented patent drafting assistant that helps patent experts draft claims from a corporate patent knowledge base and uploaded invention research reports. See [Architecture](docs/ARCHITECTURE.md) for the component boundaries.

## Status

- **Implemented: Phase 1, data ingestion and validation.** `packages/domain`, `packages/rag/ingestion` and `packages/evaluation` turn the corporate element-definition spreadsheet into validated, linked JSONL files (patents, elements, definitions) and produce a data quality report. See [docs/PHASE1_DATA_PREPARATION.md](docs/PHASE1_DATA_PREPARATION.md) for usage, schemas and verification results.
- **Planned:** retrieval (`contextual_rag`), the drafting agents and LangGraph workflow, model adapters, the API and web app, deployment and CI. These directories still contain empty placeholders.

Datasets are kept locally under `data/` and are excluded from Git.
