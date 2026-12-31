# Phase 4.5 — Automated On-Demand Per-Unsur Tanım Generation Workflow

> **Status:** Implemented & mock-tested (**249 / 249** unit tests passing, exit code `0`). Live multi-target end-to-end execution remains **manual** via Developer Workbench (`authorize_remote_calls=True`). Do **not** describe the Phase 4.4 pilot or Phase 4.5 mocked tests as expert-validated.

---

## 1. Motivation

Before Phase 4.5, generating a Tanım required manually navigating Stages 4–5 (Patent-Level Retrieval & Selection), Stages 6–7 (Element-Level Retrieval & Historical Tanım Selection), and Stage 11 (Two-Branch Tanım Generation) separately for each target Unsur. Phase 4.5 composes all existing retrieval services, Phase 4.3 two-branch generation agents, dependency-aware caches, anti-leakage checks, and atomic persistence into a single checkpointable, on-demand orchestration workflow while **preserving all manual pages untouched**.

---

## 2. Two-Layer Architecture

- **Layer A — Shared Invention-Level Processing (executed once & reused):**
  - Document Intake, Invention Analysis, approved `Tüm Unsurlar`, hierarchy, shared context, Patent-Level Retrieval, selected historical patent scope, approved reference mappings.
- **Layer B — Independent Per-Target Processing (sequential, failure-isolated):**
  - Stable `target_element_id` resolution → Element-Level Retrieval → historical Tanım selection policy → Branch A (historical-only) → Branch B (case-specific multimodal, no historical Tanımlar) → Branch C (synthesis) → deterministic reference resolution → validation → persistence → explicit HITL review (never auto-approved).

```mermaid
flowchart TB
    subgraph Shared["Layer A — Shared Invention-Level (Once)"]
        S1["validate_session"]
        S2["resolve_approved_unsurlar"]
        S3["resolve_selected_targets"]
        S4["resolve_shared_patent_retrieval\n(reuse session/cache if valid)"]
        S5["resolve_selected_patent_scope\n(auto_top_n=10 OR manual pause)"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    subgraph PerTarget["Layer B — Independent Per-Target (Sequential)"]
        T1["Element-Level Retrieval\n(scoped pre-Top-K + excluded IDs)"]
        T2["Historical Tanım Selection Policy\n(deterministic_diverse_top_n_v1 OR manual pause)"]
        TA["Phase 4.3 Branch A\nHistorical General Definition (NO BBF)"]
        TB["Phase 4.3 Branch B\nCase-Specific Adaptation (NO history)"]
        TC["Phase 4.3 Branch C\nFinal Synthesis + Ref Rendering + Validation"]
        TP["Atomic Per-Target Persistence\n(isolated failures)"]
        T1 --> T2 --> TA --> TB --> TC --> TP
    end

    AGG["aggregate_generation_results\n(auto_approved_count = 0)"]
    REV["human_review_gate\n(Approve / Edit & Approve / Revise 1 Target / Reject)"]
    EXP["Export Approved Records\n(ready for Phase 5.1 İstem Generation)"]

    S5 -->|selected_patent_ids| T1
    S5 -.manual missing.-> AGG
    TP --> AGG --> REV --> EXP
```

---

## 3. Selection Policies & Provisional MVP Defaults

### Patent Selection Policy
- **`manual`:** Reuses valid non-empty user selection; otherwise pauses with `awaiting_patent_selection`.
- **`auto_top_n` (default `10`):** Selects up to Top-10 eligible patents after anti-leakage exclusions; explicitly tagged `selection_source="automatic_top_n"` (`is_human_approved=False`).

### Historical Tanım Selection Policy
- **`manual`:** Reuses valid existing selection; otherwise pauses the target with `awaiting_historical_selection`.
- **`auto_top_n` (`deterministic_diverse_top_n_v1`, default `3`):** Zero LLM/embedding calls. Deduplicates by `definition_id` and normalized definition text, then applies 3 deterministic passes within a conservative top window: (1) unseen patent & unseen element, (2) unseen element, (3) strict rank order fallback. Explicitly logs `diversity unavailable` when all candidates share one patent/element.

### Provisional MVP Retrieval Defaults (User-Overridable)

| Level | Query | Candidate Rep | Model | Strategy | Sem / BM25 Depth | Top-K | RRF `k` (w_sem / w_bm25) | BGE Reranker |
|---|---|---|---|---|---|---|---|---|
| **Patent-Level** | `all_elements` | `all_elements` | `embeddinggemma-2-hf-fp32` | `hybrid_rrf` | `50 / 50` | `20` | `60 (1.0 / 1.0)` | OFF |
| **Element-Level** | `target_only` | `name_only` | `qwen3-embedding-0.6b-hf-fp16` | `hybrid_rrf` | `50 / 50` | `10` | `60 (1.0 / 1.0)` | OFF |

- **Branch B default modality:** `combined_text_and_image`.
- **Branch B default `include_search_report`:** `False` (explicitly opt-in).
- **No silent fallbacks:** Hybrid Retrieval never silently switches to BM25, and LLM providers/models never silently switch.

---

## 4. Dependency Graph, Caching & Staleness

- **Reuse:** Adding a second target (e.g., `Pompa` after `Dişli`) reuses Document Intake, Invention Analysis, approved `Tüm Unsurlar`, shared Patent-Level Retrieval, and compatible patent scope without regenerating `Dişli`.
- **Historical selection change on `E08`:** Invalidates `E08` Branch A and propagates staleness to `E08` Final Synthesis (`session_state.py`), while preserving `E08` Branch B and unrelated targets (`E09`, `E10`).
- **Reference-number edit:** Deterministically re-renders drafts (`0` LLM calls) and flags affected approved records for renewed review.
- **Endpoint URL change:** Cache keys exclude ephemeral Cloudflare URLs and secrets.
- **Checkpoint persistence:** Stored atomically at gitignored `evaluations/developer_workbench/state_store/<session_id>/automated_tanim_workflow.json`.

---

## 5. Observed Phase 4.4 Pilot Findings (P0257 / `Dişli` — Recorded Separately)

From persisted manual pilot artifacts in `evaluations/developer_workbench/state_store/sess-b25a4ccf/` (read-only metadata inspection — **no live metrics invented**):
- Target **`E08` (`Dişli`)** completed Branch A, Branch B, and Final Synthesis (`execution_status="completed"`).
- **Branch A sufficiency:** `partial` — all 3 manually selected historical definitions came from one patent/element (`P0420`, `kremayer dişli`, def IDs `4055`, `4061`, `4062`), limiting historical diversity.
- **Branch B sufficiency:** `partial` — `actual_modality_executed="multimodal_text_and_image"` with **19** submitted images; visible supporting evidence was textual.
- **Final validation:** `valid_with_warnings` due to unresolved reference placeholders (`['E09', 'E06', 'E08', 'E10']`).
- **Human review status:** `pending` (partial qualitative alignment observed against visible expert definitions; **human-confirmed quality evaluation remains pending**).

---

## 6. Anti-Leakage & Human Approval Lifecycle

- Pre-ranking exclusion of test patent + duplicate DB IDs enforced across Patent-Level Retrieval, Element-Level Retrieval, selection policy validation, and replayed caches.
- Branch A receives **zero** BBF text/images; Branch B receives **zero** historical Tanım records.
- Mode B expert Tanım comparison (`load_read_only_expert_tanim_for_comparison`) is read-only and post-generation only.
- Automated runs report `auto_approved_count = 0`. Original AI-generated text and human-edited approved text are stored separately. Only explicitly approved, non-stale records are exported for future **Phase 5.1 — İstem Generation**.

---

## 7. Manual Live Verification Instructions

1. Start Workbench: `.venv\Scripts\streamlit.exe run apps/developer_workbench/app.py`.
2. Load `P0257` in **Stage 1** and ensure **Stage 2** + **Stage 3** approvals are ready.
3. Open **⚡ Automated Tanım Generation** (top nav or sidebar).
4. Select `Dişli` + one additional approved target (e.g., `Pompa` or `Hazne` if present).
5. Inspect the dry-run **Workload Estimate**, verify remote endpoint health in **System Status**, check the explicit authorization checkbox, and click **▶ Run Selected**.
6. Inspect intermediate Branch A/B/C outputs, edit reference mappings (`0` LLM calls), review/approve each target individually, and export the approved JSON.

---

## 8. Files Created & Modified

**Created:**
- `packages/graphs/automated_tanim_workflow.py`
- `apps/developer_workbench/services/automated_tanim_service.py`
- `apps/developer_workbench/pages/automated_tanim_view.py`
- `tests/unit/workbench/test_phase45_automated_tanim_workflow.py`
- `docs/phase_4/phase_4_5_automated_tanim_workflow.md`

**Modified:**
- `packages/graphs/__init__.py`
- `apps/developer_workbench/services/session_store.py`
- `apps/developer_workbench/state/session_state.py` (added `automated_workflow_state` + Branch A/B → Final Synthesis staleness propagation)
- `apps/developer_workbench/components/layout.py`
- `apps/developer_workbench/components/workflow_nav.py`
- `apps/developer_workbench/app.py`
- `apps/developer_workbench/services/architecture_catalog.py`
- `docs/developer_workbench.md`

---

## 9. Verification & Frozen Prompt Integrity

- **`tests/unit/workbench`:** `81 / 81` passed (`6.001s`)
- **`tests/unit/evaluation`:** `96 / 96` passed (`6.181s`)
- **`tests/unit/rag`:** `58 / 58` passed (`1.164s`)
- **`tests/unit/graphs`:** `14 / 14` passed (`0.193s`)
- **Total:** **`249 / 249` unit tests passing** (exit code `0`)
- **Headless imports:** `app`, `automated_tanim_view`, `automated_tanim_service`, `automated_tanim_workflow` → `ALL HEADLESS IMPORTS OK`
- **All 7 frozen prompts verified unchanged byte-for-byte (SHA-256)** in `test_12_checkpoint_recovery_progress_rows_and_frozen_hashes`.

---

## 10. Known Limitations & Future Improvements Backlog (Deferred)

**Known limitations:**
- Live multi-target Phase 4.5 execution has not been run yet (manual authorization required).
- Targets execute sequentially in this MVP (no uncontrolled parallel API requests).
- No automated semantic accuracy score or LLM Critic exists yet for generated Tanım outputs.

**Deferred backlog (NOT implemented in Phase 4.5):**
- Improved semantic Unsur evaluation using embeddings
- LLM-assisted expert alignment
- Human-confirmed benchmark evaluation
- Contextual retrieval representation ablations
- Query enrichment & HyDE-style retrieval
- Global vs scoped retrieval optimization
- Cross-Encoder tuning
- Advanced historical example diversity
- Multiple independent Tanım suggestions per Unsur
- Improved patent-style definition conciseness
- Text-only vs multimodal generation comparison
- Advanced Tanım Critic and evaluation agents
- LLM model and prompt optimization
