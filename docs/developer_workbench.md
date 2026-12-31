# ARIES Developer & Research Workbench

An internal, local-only Streamlit control center for developing, inspecting, tracing, and scientifically evaluating the ARIES / TUSAŞ LIFT UP patent drafting pipeline.

> **Important:** This is **NOT** the final patent expert-facing product. It reuses existing `packages/` components directly and never creates a parallel RAG architecture or modifies PostgreSQL data, frozen prompts (`v1`/`v2`), or historical benchmark artifacts.

---

## Startup Command

Install optional workbench dependencies (once, into `.venv`):

```powershell
.venv\Scripts\python.exe -m pip install streamlit pypdf
```

Launch locally on `127.0.0.1:8501`:

```powershell
.venv\Scripts\streamlit.exe run apps/developer_workbench/app.py
```

Local-only server defaults are configured in [`.streamlit/config.toml`](../.streamlit/config.toml) (`address = "127.0.0.1"`, `gatherUsageStats = false`, `showSidebarNavigation = false`).

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Streamlit UI\napps/developer_workbench/{app.py,components/,pages/}"]
    STATE["Typed Session State\nstate/session_state.py"]
    SVC["UI-Independent Services\nservices/*.py"]
    CACHE["Gitignored Local Cache & Sessions\nevaluations/developer_workbench/"]
    DOM["packages/domain + prompts + models"]
    GRAPH["packages/agents + graphs/unsur_workflow.py"]
    RAG["packages/rag/{retrieval,database,search/*}"]
    EVAL["packages/evaluation/{metrics,unsur_*,*_benchmark}"]
    PG["PostgreSQL + pgvector (Read-Only)\n352 patents · 5,796 elems · 9,184 defs · 139,872 vectors"]
    COLAB["Optional Remote Services\nEmbeddings & BGE Reranker (/health, explicit run only)"]

    UI --> STATE
    UI --> SVC
    SVC --> CACHE
    SVC --> DOM
    SVC --> GRAPH
    SVC --> RAG
    SVC --> EVAL
    RAG --> PG
    RAG -.explicit button only.-> COLAB
```

---

## Implemented vs Planned Pipeline Stages

| Stage | Status | Backing Module(s) |
|---|---|---|
| 1. Document Intake | Implemented | `services/document_intake_service.py`, `packages/evaluation/unsur_cases.py` |
| 2. Invention Analysis | Implemented | `packages/agents/invention_analysis.py` |
| 3. Unsur Extraction | Implemented | `packages/agents/element_suggestions.py`, `packages/graphs/unsur_workflow.py` |
| 4. Expert Comparison | Implemented | `packages/evaluation/unsur_comparison.py`, `semantic_review.py` |
| 5. HITL Review | Implemented | `ElementReviewDecision`, `extract_approved_element_names` |
| 6. Patent-Level Retrieval | Implemented | `packages/rag/retrieval.py`, `search/{semantic,bm25,fusion,hybrid,reranking}.py` |
| 7. Patent Selection | Implemented | Manual / Top-N selection in `session_state.py` |
| 8. Element-Level Retrieval | Implemented | All 5 definition reps × 4 pre-Top-K scopes |
| 9. Historical Tanım Selection | Implemented | Structured evidence bundle (no generation) |
| 10. Knowledge Aggregation | Implemented (Phase 4.1) | `packages/agents/knowledge_aggregation.py`, `pages/knowledge_aggregation_view.py` |
| 11. Tanım Generation | Implemented (Phase 4.3 MVP) | `packages/agents/element_definitions.py`, `packages/graphs/tanim_generation_workflow.py`, `pages/tanim_generation_view.py` |
| 12. Tanım Evaluation | **Planned (Disabled)** | `packages/agents/critic.py` (0-byte stub) |
| 13. İstem Generation | **Planned (Disabled)** | `packages/agents/claims.py` (0-byte stub) |

---

## Supported vs Unsupported Configurations

**Supported:**
- Document formats: `.docx`, `.pdf` (text layer + embedded JPEG extraction), `.txt`, `.md`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`.
- Active embedding models: `qwen3-embedding-0.6b-hf-fp16` (1024d), `patentsberta-fp16` (768d), `embeddinggemma-2-hf-fp32` (768d).
- Stored representations (all 21 active model×rep combinations):
  - Patent (`scope='patent'`): `all_elements` (ID 28), `title_all_elements` (ID 29).
  - Definition (`scope='definition'`): `name_only` (1), `name_definition` (2), `name_definition_title` (3), `name_definition_elements` (4), `full_context` (5).
- Query formulations: Patent (`all_elements`, `title_all_elements`); Element (`element_name_only`, `element_plus_all_elements` — never includes target `Tanım`).
- Retrieval strategies: Pure Semantic (pgvector Exact KNN), Turkish-aware BM25Okapi (1 doc per distinct `element_id`), Hybrid RRF, optional `BAAI/bge-reranker-v2-m3` Cross-Encoder (depth `10/20/30/50`).
- Offline replay of Phase 2.2–2.6 Unsur outputs and Phase 3.2–3.4 retrieval benchmarks.

**Unsupported / Explicit Limitations:**
- Legacy `.doc`, `.pptx`, `.cdr`, `.emf`/`.wmf`, and scanned/image-only PDF OCR are flagged explicitly and not silently skipped or guessed.
- Unimplemented agents (`element_definitions.py`, `claims.py`, `specification.py`, `critic.py`, `paraphrase.py`) and stub search modules (`contextual.py`, `exact.py`, `synonyms.py`) are displayed as planned/disabled.
- No automatic Colab start/restart, no hidden inference on page load or widget changes.

---

## Data Leakage Protection Strategy

1. **Input Quarantine (`classify_case_files` & `assert_allowed_model_input_path`):** Separates pre-drafting model-visible inputs (BBF, inventor notes, approved images, optional Araştırma Raporu) from evaluation-only references (`application_as_filed.pdf`, final Tarifname, expert Unsur lists, relevance judgments).
2. **Pre-Top-K Source Exclusion (`resolve_source_patent_exclusions`):** Matches `patent_code`, `file_name`, and normalized `title` against PostgreSQL to exclude the source patent **and all duplicate/alias DB rows**. Hard-blocks retrieval (`validation_status="BLOCKED"`) if a completed case's identity cannot be verified.
3. **Invariant Enforcement Across Every Stage:** `exclude_patent_ids` is passed before Top-K selection into Semantic KNN, BM25, Hybrid RRF, Cross-Encoder reranking, and Stage 8 patent-scope filtering, and re-verified with `assert_no_leaked_patents`.
4. **Provenance Tagging:** Using expert Unsurlar as controlled retrieval input requires explicit opt-in and labels the run `expert_controlled` (never mixed with `ai_approved_hitl` end-to-end runs).

---

## Cache & Checkpoint Behavior

All developer workbench cache files, uploads, saved sessions, incremental per-Unsur state, and blinded annotations live under gitignored **`evaluations/developer_workbench/`**:

- **URL-independence:** Ephemeral Cloudflare tunnel URLs and secret keys are stripped before SHA-256 cache-key computation.
- **Stable per-Unsur persistence (v2):** Element retrieval results (`element_retrieval_results_by_id`) and historical Tanım selections (`selected_historical_definitions_by_id`) are keyed strictly by `target_element_id` (`E01`, `E02`, …) and persisted atomically under `state_store/<session_id>/` for interruption/resume and restart recovery without inference.
- **Independent per-Unsur cache (`element_retrieval_item_v2`):** Each target is cached separately. Shared `all_invention_elements` only invalidates contextual queries (`element_plus_all_elements` or `weighted_target_context`); `scope_patent_ids` only invalidates filtered scopes, leaving `entire_corpus` untouched.
- **Corpus snapshot safety:** `resolve_corpus_snapshot_hash()` computes a lightweight read-only PostgreSQL fingerprint; `"unknown"` / `"unverified"` hashes are refused for silent cache reuse.
- **Query vector & BGE reuse:** Cached under `cache/query_vectors/index.json` and `cache/bge_scores.json` — reused across candidate representations and ranking configs.
- **Unknown-revision guard:** If `model_revision` is `"unknown"` and the active server `instance_fingerprint` differs from the cached entry, returns `UNKNOWN_REVISION_MISMATCH` rather than silently reusing incompatible scores.
- **Staleness & Phase 4.1/4.3 contracts:** Dependency tracking marks individual target results, selections, Branch A (`tanim_historical_general_def_v1`), Branch B (`tanim_case_specific_adaptation_v1`), and Final Synthesis (`tanim_final_synthesis_v1`) `stale` independently when only their own dependencies change. Reference-number edits re-render drafts with `0` LLM calls and flag affected approvals for renewed review. See [`docs/phase_4/phase_4_3_two_branch_tanim_generation_mvp.md`](phase_4/phase_4_3_two_branch_tanim_generation_mvp.md) for the Phase 4.3 two-branch MVP architecture and deferred roadmap.

---

## Running Phase 3.5 Contextual Representation Benchmark from the UI

1. Open **System Status** and click **Refresh Status (DB + Remote /health)** to confirm PostgreSQL and Colab endpoints are reachable (zero paid inference).
2. Navigate to **Benchmark Lab → Phase 3.5 Batch Benchmark**.
3. Follow the recommended staged workflow:
   - **Stage 1 (`semantic_representation_isolation`):** Select `patent` or `element`, pick models & representations, inspect the experiment matrix and max embedding call count (query vectors are automatically reused across candidate representations).
   - **Stage 2 (`shortlisted_hybrid_rrf`):** Evaluate shortlisted semantic representations paired with Turkish-aware BM25 representations via RRF.
   - **Stage 3 (`shortlisted_bge_reranking`):** Run `BAAI/bge-reranker-v2-m3` at Top-20 (`bge_depth=20`) on shortlisted hybrids.
   - **Exhaustive mode** requires explicit opt-in (`Allow Exhaustive Opt-In`).
4. Check the remote authorization box and click **▶ Run / Resume Phase 3.5 Benchmark**.
5. Outputs, atomic `checkpoint.json`, `query_vector_cache.json`, `bge_score_cache.json`, preserved `qrels_v4.json`, `comparison.csv`, and `report.md` are written under **`evaluations/retrieval/phase_3_5/<run_name>/`**. If Colab disconnects, click the same button after reconnecting to resume from the checkpoint without rerunning completed experiments.

*(Note: Manual experiments inside Workflow Stages 6–9 are stored separately under `evaluations/developer_workbench/` and are never labeled as completed scientific benchmarks.)*

---

## Automated Tanım Generation (Phase 4.5) & Semantic Unsur Evaluation (GT-A / GT-B)

- **⚡ Automated Tanım Generation** (top navigation & sidebar): Orchestrates shared Patent-Level Retrieval once and runs independent per-target Element-Level Retrieval, historical Tanım selection policy, and Phase 4.3 two-branch Tanım Generation (`Branch A` historical-only, `Branch B` multimodal case-specific, `Branch C` synthesis) with checkpoint/resume and explicit HITL approval. See [`docs/phase_4/phase_4_5_automated_tanim_workflow.md`](phase_4/phase_4_5_automated_tanim_workflow.md).
- **Semantic Unsur Evaluation (Stage 3 & Benchmark Lab → Unsur Evaluation Lab)**: Immutable extraction attempt history, GT-A (consolidated Excel) vs GT-B (prepared Tarifname) separation, global 1-to-1 Hungarian alignment, 10-class taxonomy, provisional vs human-confirmed metric separation, Attempt A vs B comparison, and CSV/JSON exports. See [`docs/phase_2/semantic_evaluation_upgrade.md`](phase_2/semantic_evaluation_upgrade.md).

---

## Verification & Tests

Run the full unit test suite (including workbench tests + existing 131-test regression baseline):

```powershell
$env:PYTHONPATH='.'
.venv\Scripts\python.exe -m unittest discover -s tests/unit/workbench -p "test_*.py" -v
.venv\Scripts\python.exe -m unittest discover -s tests/unit/evaluation -p "test_*.py"
.venv\Scripts\python.exe -m unittest discover -s tests/unit/rag -p "test_*.py"
.venv\Scripts\python.exe -m unittest discover -s tests/unit/graphs -p "test_*.py"
```

Verified result: **248 / 248 unit tests passing** (`80` workbench incl. Phase 4.3 & Phase 4.5 + `96` evaluation incl. Semantic Unsur Evaluation + `58` rag + `14` graphs).
