# ARIES Phase 2 Technical & Experimental Documentation (Phases 2.1–2.5)

This directory provides the authoritative, sanitized, and reproducible technical record for **Phase 2** of the **ARIES Patent Drafting Assistant** MVP (TUSAŞ LIFT UP project), covering the progression from initial LangGraph workflow infrastructure through independent held-out multimodal evaluation.

> **Status & Scope Notice**
> - **Implemented in Phase 2:** Multi-document LangGraph `StateGraph` workflow, OpenAI `gpt-6.1-terra` Responses API integration, native Pydantic Structured Outputs, multimodal technical image support, versioned Turkish Unsur Extraction prompts (`v1` and `v2`), human-in-the-loop (HITL) `interrupt` / `Command(resume=...)` review, deterministic exact + contextual semantic evaluation pipelines, and real evaluation across 5 TUSAŞ patent cases (3 development, 2 held-out).
> - **Preserved Unchanged from Phase 1:** PostgreSQL + pgvector schema, 91,840 existing embeddings, and `packages/rag/` ingestion/embedding infrastructure.
> - **Deferred to Phase 3+:** Embedding model integration at inference time, semantic/hybrid RAG retrieval, cross-encoder reranking, `Tanım` generation, `Claim` generation, persistent `PostgresSaver` checkpointing, and frontend UI.
> - **Provisional Semantic Metrics:** All contextual semantic metrics reported in Phase 2 remain **`human_review_status = pending`** until formally reviewed by a patent expert.

---

## Documentation Index

| Document | Contents |
|---|---|
| [architecture.md](architecture.md) | LangGraph `StateGraph`, Mermaid diagrams, agents, `StructuredChatModel` & OpenAI adapter, Pydantic schemas, multimodal handling, HITL flow, checkpointing, evaluation pipeline, and Implemented vs. Planned matrix. |
| [implementation_history.md](implementation_history.md) | Chronological engineering log for Phases 2.1, 2.2, 2.2.1, 2.3, 2.4, and 2.5 (files, dependencies, bugs fixed, test progression `12 → 69`). |
| [prompt_engineering.md](prompt_engineering.md) | Evolution of Turkish runtime prompts `v1` and `v2`, SHA-256 hashes, rule-by-rule rationale, regressions/trade-offs, and anti-overfitting separation. |
| [experimental_methodology.md](experimental_methodology.md) | Design of Experiments A–D, controlled vs. manipulated variables, input/image preparation, anti-leakage guards, semantic adjudication taxonomy, 1-to-1 TP invariants, and caveats. |
| [evaluation_results.md](evaluation_results.md) | Complete authoritative metrics from Experiments A–D (Exact & Provisional Semantic P/R/F1/**F2**, micro/macro, per-patent, source availability, evidence/hierarchy, tokens, latency, cost, tests). |
| [architectural_decisions.md](architectural_decisions.md) | ADR-01 through ADR-15, including the HITL product design decision (high-recall candidate generation under expert control) and proposed future user-study metrics. |
| [limitations_and_future_work.md](limitations_and_future_work.md) | Candid limitations, open risks, and the Phase 3 roadmap for Contextual RAG and `Tanım` generation. |

---

## Headline Experimental Progression (Experiments A–D)

All real runs used **`gpt-6.1-terra`** (`reasoning_effort=medium`, Responses API, `store=False`, external tracing disabled, 2 primary LLM calls per patent, **0 retries**, **0 schema validation failures** across all 22 API calls).

| Experiment | Split (`n`) | Prompt | Modality | Expert / AI | Exact Micro F1 | Sem Micro F1 *(provisional)* | Sem Micro F2 *(provisional)* | Source-Avail Recall | Redundant / Unsupported | Total Cost (USD) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **A** (Phase 2.2 / 2.2.1) | Dev (`3`) | `v1` | Text-only | 41 / 35 | `0.0526` | `0.5526` | `0.5276` | `0.5526` (`21/38`)* | 4 / 0 | `$0.081402` |
| **B** (Phase 2.3) | Dev (`3`) | `v1` | Text + 21 imgs | 41 / 45 | `0.0930` | `0.6279` | `0.6459` | `0.7105` (`27/38`) | 6 / 0 | `$0.145478` |
| **C** (Phase 2.4) | Dev (`3`) | `v2` | Text + 21 imgs | 41 / 42 | `0.1205` | `0.6747` | `0.6796` | `0.7368` (`28/38`) | 2 / 0 | `$0.118092` |
| **D** (Phase 2.5) | **Held-out (`2`)** | `v2` (frozen) | Text + 12 imgs | 45 / 35 | **`0.1500`** | `0.5750` | `0.5349` | **`0.7188` (`23/32`)** | **0 / 0** | `$0.092329` |
| **E-Dev** (Phase 2.6 / 2.6.1) | Dev (`3`) | `v2` (frozen) | Text + 21 imgs + Report | 41 / 50 | `0.0659` | `0.5934` | `0.6308` | `0.7105` (`27/38`) | `5 / 0` | `$0.183883` |
| **E-Held-out** (Phase 2.6 / 2.6.1) | **Held-out (`2`)** | `v2` (frozen) | Text + 12 imgs + Report | 45 / 41 | `0.0698` | `0.5581` | **`0.5430`** | **`0.7273` (`24/33`)** | `2 / 0` | `$0.124888` |

\* For Experiment A (text-only), text-available Recall is `0.6000` (`21/35`), while all-source-available Recall (including 3 `image_only` elements) is `0.5526` (`21/38`). See [evaluation_results.md](evaluation_results.md) for full denominators and macro/per-patent breakdowns.

---

## Frozen Prompt Hashes

| Prompt Version | Authoritative File | SHA-256 (stripped UTF-8) |
|---|---|---|
| `v1` | `packages/prompts/unsur_extraction_v1.md` | `42f1184dec46e38bba49e94e84619604fa373bc696577d3c510847c6fd0a7c33` |
| `v2` | `packages/prompts/unsur_extraction_v2.md` | `213129b7a319e8de7868d63cb3ba8774a3dc169b27283e792be3af2eb424bd10` |

Both prompt files are verified unchanged by automated unit tests (`69/69` unit & regression tests passing).

---

## Confidentiality & Repository Hygiene

To protect confidential TUSAŞ patent disclosures and personal data (PII):

- **Tracked (`docs/phase_2/`, `packages/`, `tests/`):** Sanitized technical documentation, architecture, generic engineering examples, aggregate and per-patent ID metrics, prompt instructions, and mocked unit tests only.
- **Gitignored / Local-only (NEVER committed):**
  - `.env` (API keys and database credentials)
  - `data/evaluation/*` (original BBF files, meeting notes, Q&A documents, CAD drawings, final filed specifications, expert reference lists, and local adjudication JSON manifests)
  - `evaluations/*` (raw AI outputs, run metadata, comparison CSVs/reports, and the private local index `evaluations/unsur_extraction/phase_2_private_technical_report.md`)
