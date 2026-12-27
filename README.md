# Patent Agent

Monorepo for a research-oriented patent drafting assistant that helps patent experts draft claims from a corporate patent knowledge base and uploaded invention research reports. See [Architecture](docs/ARCHITECTURE.md) for the component boundaries.

## Status

- **Implemented: Phase 1, data ingestion and validation.** `packages/domain`, `packages/rag/ingestion` and `packages/evaluation` turn the corporate element-definition spreadsheet into validated, linked JSONL files (patents, elements, definitions) and produce a data quality report. See [docs/PHASE1_DATA_PREPARATION.md](docs/PHASE1_DATA_PREPARATION.md) for usage, schemas and verification results.
- **Implemented: Phase 2, case document preparation and preliminary experiments.** `rag.documents` prepares pilot case archives (DOCX/PDF text, tables, images, scanned-page flags, heuristic content labels, redaction); `rag.retrieval` and `evaluation` provide retrieval baselines, benchmarks, metrics and experiment runners; `agents.element_suggestions` and `models.qwen_vl` implement the multimodal extraction pipeline, run through the Colab notebooks in `notebooks/colab`. See [docs/PHASE2_EXPERIMENTS.md](docs/PHASE2_EXPERIMENTS.md) for commands, measured results and limitations.
- **Planned:** OCR, expert verification of references and labels, the remaining drafting agents and LangGraph workflow, Ollama/vLLM adapters, the API and web app, deployment and CI.

Datasets, extracted files, embeddings, model caches and experiment outputs are kept locally under `data/` and are excluded from Git.
