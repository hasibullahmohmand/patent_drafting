# Phase 5 — Evidence-Grounded Turkish Patent Claim Generation (`İstemler`)

> **Status:** Implemented, unit-tested, and live-benchmarked (Track A: **5/5** completed patents; Track B E2E: **1/5** full completion `P0485`, 4/5 hit transient network/evidence limits; holdout `P0400` absent on disk). Automated metrics are **not** expert-confirmed legal validity.

---

## 1. Architecture & Integration

Phase 5 extends the existing ARIES pipeline without replacing or refactoring Phases 1–4.5:

- **Input:** Consumes Phase 4.5 finalized/approved `Tanım` records (`ApprovedTanimRecord` / `GeneratedTanimRecord`), `CaseSpecificAdaptationOutput`, `UnsurReferenceMapping`, `ExtractedElement`, `InventionAnalysisResult`, and admissible `SourceDocument` evidence via `assemble_claim_generation_input(...)`. Never regenerates already approved Tanımlar.
- **LLM Boundary:** Reuses `packages/models/llms/base.py` (`StructuredChatModel`, `LLMCallRecord`, `load_llm_config`, `create_chat_model`) and agent helpers from `packages/agents/knowledge_aggregation.py`.
- **LangGraph Workflow:** `packages/graphs/claim_generation_workflow.py` (`StateGraph`, `InMemorySaver`, optional HITL `interrupt()`).
- **Developer Workbench:** Stage 13 (`istem_generation`) enabled in `WORKFLOW_STAGES`, routed from `app.py` to `claim_generation_view.py` with all 9 inspection tabs, Graphviz DAG visualization (`st.graphviz_chart`), and Mode B post-generation-only Ground Truth comparison.

```mermaid
flowchart TD
    IN["Phase 4.5 Finalized Tanımlar + Context"] --> P51["5.1 analyze_claim_features"]
    P51 --> P52["5.2 plan_claims"]
    P52 --> P53["5.3 build_dependency_graph"]
    P53 --> P53V{"validate_dependency_graph"}
    P53V -->|invalid & retries left| P52
    P53V -->|invalid & exhausted| HITL["5.6 human_claim_review"]
    P53V -->|valid| P54["5.4 draft_claims"]
    P54 -->|plan_revision_requested| P52
    P54 --> P55["5.5 validate_claims\n(13 deterministic + semantic LLM)"]
    P55 -->|plan_revision_needed| P52
    P55 -->|repairable & retries left| REV["revise_draft"] --> P55
    P55 --> HITL
    HITL -->|edit / deps / regen / accept| REVAL["revalidate_after_review"] --> HITL
    HITL -->|approve_all / reject| FIN["finalize_istemler"] --> END((END))
```

---

## 2. Frozen Phase 5 Prompt Registry (`v1`)

All 7 pre-existing Phase 2–4.5 frozen prompt `.md` files remain **byte-for-byte unchanged**.

| Prompt Stage | File | SHA-256 |
|---|---|---|
| `claim_feature_analysis` (`v1`) | `packages/prompts/claim_feature_analysis_v1.md` | `dfc63da6e4551a9787f1d2d0a6cebc18fdf2a1f2301dc19aca317f0995367501` |
| `claim_planning` (`v1`) | `packages/prompts/claim_planning_v1.md` | `95ce3c824698bb94b188307856170f5aca09040ee9897bdecf437bb17e865d64` |
| `claim_drafting` (`v1`) | `packages/prompts/claim_drafting_v1.md` | `3cb5c6ed1de1ddc27e1a5eb8cc9a0d187750575f8cd58068f0e9d3c6c12f42db` |
| `claim_semantic_validation` (`v1`) | `packages/prompts/claim_semantic_validation_v1.md` | `03fadfcca2ccb54dbe777ecb6e8e8f502124894701fa9970f9cf2dff04beae69` |

---

## 3. Files Created & Modified

**Created:**
- `packages/domain/claims.py`
- `packages/prompts/claim_generation.py`
- `packages/prompts/claim_feature_analysis_v1.md`
- `packages/prompts/claim_planning_v1.md`
- `packages/prompts/claim_drafting_v1.md`
- `packages/prompts/claim_semantic_validation_v1.md`
- `packages/graphs/claim_generation_workflow.py`
- `packages/evaluation/claim_ground_truth.py`
- `packages/evaluation/claim_evaluation.py`
- `apps/developer_workbench/services/claim_generation_service.py`
- `apps/developer_workbench/pages/claim_generation_view.py`
- `tests/unit/graphs/test_claim_generation_workflow.py`
- `tests/unit/evaluation/test_phase5_claim_evaluation.py`
- `tests/unit/workbench/test_phase5_claim_workbench.py`
- `docs/phase_5/phase_5_claim_generation.md`

**Modified:**
- `packages/agents/claims.py` (implemented from 0-byte stub)
- `packages/domain/__init__.py`
- `packages/agents/__init__.py`
- `packages/prompts/__init__.py`
- `packages/graphs/__init__.py`
- `apps/developer_workbench/state/session_state.py`
- `apps/developer_workbench/services/session_store.py`
- `apps/developer_workbench/app.py`
- `apps/developer_workbench/services/architecture_catalog.py`
- `tests/unit/workbench/test_phase41_knowledge_aggregation.py` (updated Stage 13 assertion `False → True`)
- `tests/unit/workbench/test_phase43_tanim_generation.py` (updated Stage 13 assertion `False → True`)

---

## 4. Key Design Highlights

- **Pure-Python DAG (`build_claim_dependency_graph`):** Kahn topological sort with stable `(is_dependent, min_parent_number, planner_index)` tie-breaking, cycle/self-ref/missing-parent/future-ref checks, polynomial per-node guaranteed/possible feature inheritance validation (evaluating OR/range parents independently), alternative embodiment sibling enforcement, Mermaid & Graphviz DOT exports.
- **Deterministic Validation (13 Checks):** Sequential numbering, unique IDs/numbers, claim types, independent/dependent rules, DAG acyclicity, no future refs, Turkish dependency wording vs structured metadata, approved element/reference consistency (no invented refs), valid evidence/element/feature IDs, drafting template phrasing, exact `istemler_text` consistency, and duplicate detection.
- **Strict Ground Truth Isolation:** Ground truth PDFs (`application_as_filed.pdf`) are parsed only in evaluation (`packages/evaluation/claim_ground_truth.py`), verified to exact `59/59` claims (`5` independent, `54` dependent), with raw text preserved verbatim and anomalies flagged without mutation.
- **Benchmark Report:** See [`evaluations/claim_generation/phase_5_dev/phase5_benchmark_report.md`](../../evaluations/claim_generation/phase_5_dev/phase5_benchmark_report.md).
