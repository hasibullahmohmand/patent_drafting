# Phase 4.3 — Two-Branch Tanım Generation Agent & Working MVP

**Status:** **Implemented & Mock-Tested (`209 / 209` unit tests passing) · Live End-to-End Verification PENDING**  
**Scope:** Functional MVP for generating grounded Turkish patent definitions (`Tanım`) for individually selected approved Unsurlar using the original ARIES two-branch methodology.  
**Preserved Artifacts:** Frozen `knowledge_aggregation_v1.md` (SHA-256 `08590cc94055870d09379d9eecc43b9a58554894fb0258dce129e485b5e8cfbe`), `unsur_extraction_v1.md`, `unsur_extraction_v2.md`, Phase 2/3 artifacts, PostgreSQL corpus data, Google Colab, Cloudflare URLs, and `.env` remain untouched.

---

## 1. Original ARIES Two-Branch Methodology

Each Turkish patent `Tanım` combines two **independently derived** components before final synthesis:

1. **Dal A — Genel Geçer Tanım (General Definition):** derived strictly from historical patent `Tanım` records selected via RAG (`"BBF yok, Tüm Unsurlar Excel'ine RAG uygulanması"`).
2. **Dal B — Buluşa Özgü Uyarlama (Case-Specific Adaptation):** derived strictly from the current invention's permitted BBF text, technical images, and approved Unsurlar (no historical `Tanım` records).

Illustrative structure from the project methodology (example only, not hardcoded):
- **General Definition (Branch A):** `"boylu boyunca silindirik formda uzanan"`
- **Case-Specific Adaptation (Branch B):** `"Gövde [E02] ile durdurucu [E03] arasında yer alan"`
- **Synthesized Output with Deterministic Square-Bracket References:** `"Gövde [2] ile durdurucu [3] arasında yer alan, boylu boyunca silindirik formda uzanan bir şaft [4]."`

---

## 2. Two-Branch Architecture Diagram

```mermaid
flowchart TD
    S1["Stage 1-3: Document Intake,\nInvention Analysis & Approved Unsurlar"]
    S6["Stage 6-7: Shared Patent-Level\nRetrieval (reusable across invention)"]
    TGT["Target Unsur Selection\n(stable element_id e.g. E04)"]

    subgraph BA["Branch A — Historical-Only (NO BBF Text / Images)"]
        ER["Stage 8: Element-Level Retrieval"]
        SEL["Stage 9: Historical Tanım Selection"]
        HGD["Historical-Only Strategy\nhistorical_only_general_definition\n(Prompt: historical_general_definition_v1.md)"]
        OUTA["HistoricalGeneralDefinitionOutput"]
        ER --> SEL --> HGD --> OUTA
    end

    subgraph BB["Branch B — Current Invention Only (NO Historical Tanımlar)"]
        DOCS["Permitted BBF Text + Images\n(optional Araştırma Raporu)"]
        CSA["Multimodal Case-Specific Adaptation\n(Prompt: case_specific_adaptation_v1.md)"]
        OUTB["CaseSpecificAdaptationOutput\n(Characteristics + Unsur Relationships)"]
        DOCS --> CSA --> OUTB
    end

    VALB["validate_branch_results"]
    SYN["Final Tanım Synthesis Agent\n(Prompt: tanim_generation_v1.md)\noutputs [E02] placeholders"]
    REN["Deterministic Reference Renderer\n[E02] -> [2] (or temporary [E02])"]
    VAL["Deterministic Validation\n(15 checks; NOT semantic proof)"]
    HITL["Human Review (HITL Interrupt/Resume)\nApprove / Edit & Approve / Revise / Reject"]
    APP["ApprovedTanimRecord\n(preserves original LLM outputs)"]

    S1 --> TGT
    S6 -.shared scope.-> ER
    S1 --> DOCS
    TGT --> ER
    TGT --> CSA
    OUTA --> VALB
    OUTB --> VALB
    VALB -->|branches ready| SYN
    SYN --> REN --> VAL --> HITL --> APP
    HITL -.revise with feedback.-> SYN
```

---

## 3. Strict Input-Source Separation

| Aspect | Branch A — Historical General Definition | Branch B — Case-Specific Adaptation | Final Synthesis |
| :--- | :--- | :--- | :--- |
| Input schema | `HistoricalGeneralDefinitionInput` | `CaseSpecificAdaptationInput` | `TanimGenerationInput` |
| Allowed inputs | Target ID/name/type, approved canonical names (terminology disambiguation only), optional invention title, selected historical `Tanım` records & provenance | Target Unsur, approved Unsur list & reference mappings, permitted BBF text & images, invention analysis, human notes, opt-in `search_report` | Structured outputs from Branch A + Branch B, approved element list, reference mappings, terminology notes, revision feedback |
| Forbidden inputs | BBF text, BBF images, current-invention quotations/evidence, expert final `Tanım`, eval-only docs | Raw historical `Tanım` records, historical generalizations, expert final `Tanım`, eval-only docs | Raw historical `Tanım` prose (main MVP strategy), eval-only docs |
| Automated audit | `audit_branch_message_isolation(..., branch="historical_general_definition")` | `audit_branch_message_isolation(..., branch="case_specific_adaptation")` | `validate_generated_tanim_record(...)` |

---

## 4. Textual & Visual Extraction, Relationships, and Identifiers

### 4.1 Modality Support (Branch B)
- Supported modes: `combined_text_and_image`, `text_only`, `image_only`.
- Records `actual_modality_executed` (`multimodal_text_and_image`, `text_only`, `image_only`, `text_only_no_images_available`), `images_sent_to_llm`, and `multimodal_limitation_note`.
- Explicitly raises `MultimodalUnsupportedError` if images are required and the configured LLM advertises `supports_multimodal=False` or `supports_vision=False` (never silently switches provider or modality).
- Reports `text_visual_conflict` issues instead of picking an unsupported interpretation.

### 4.2 Unsur Relationship Model (`UnsurRelationship`)
- Uses stable approved element IDs (`target_element_id`, `related_element_ids`, `related_element_names`).
- Supports multi-component relations in a single record (e.g., `positioned_between` with `related_element_ids=["E02", "E03"]`).
- Domain-flexible `relationship_type` with `STANDARD_RELATIONSHIP_TYPES` covering mechanical, electrical, optical, fluid, control, and sensing relations.
- Preserves `source_evidence_ref_ids`, `evidence_modality`, `support_status` (`textually_supported`, `visually_supported`, `supported_by_both`, `ambiguous`, `human_confirmed`), and `unapproved_related_component_mentions` for human review.

### 4.3 Three Strictly Separated Identifiers
1. **Internal element ID:** e.g. `E04` (stable tracking across stages).
2. **Patent reference number:** e.g. `4` (`UnsurReferenceMapping`, never inferred from `E04`, never copied from historical patents, supports human correction and temporary `[E04]` placeholder when unresolved).
3. **Source evidence reference:** `document_id`, `image_id`, `historical_definition_id`, page/location, quotation.

Deterministic rendering (`render_tanim_with_references`) converts `[E02]` → `[2]` strictly using `approved` or `human_corrected` mappings without uncontrolled regex replacement on prose or measurements.

---

## 5. Frozen Turkish Prompts (v1)

All new prompts are registered in `packages/prompts/__init__.py` (`list_all_registered_prompts()`), displayed in the Workbench Prompt Studio Registry, and reject overwriting `v1` with custom text:

| Prompt Name | Version | Path | Purpose |
| :--- | :---: | :--- | :--- |
| `historical_general_definition` | `v1` | `packages/prompts/historical_general_definition_v1.md` | Branch A historical-only General Definition (no BBF, no CGK overclaim, no ref copying) |
| `case_specific_adaptation` | `v1` | `packages/prompts/case_specific_adaptation_v1.md` | Branch B multimodal Case-Specific Adaptation & multi-component relations |
| `tanim_generation` | `v1` | `packages/prompts/tanim_generation_v1.md` | Final Turkish `Tanım` synthesis with `[E02]` placeholders & clean patent prose |
| `knowledge_aggregation` | `v1` | `packages/prompts/knowledge_aggregation_v1.md` | **Preserved untouched** for mixed-context post-MVP comparison |

---

## 6. Pydantic Schemas, Agents & LangGraph Workflow

- **Domain module:** [`packages/domain/tanim.py`](../../packages/domain/tanim.py) — strict LLM schemas (`HistoricalGeneralDefinitionLLMOutput`, `CaseSpecificAdaptationLLMOutput`, `TanimGenerationLLMOutput`) verified against `openai.lib._pydantic.to_strict_json_schema(...)`.
- **Branch A agent:** [`packages/agents/knowledge_aggregation.py`](../../packages/agents/knowledge_aggregation.py) — `HistoricalGeneralDefinitionConfig`, `run_historical_general_definition(...)` (`strategy="historical_only_general_definition"`).
- **Branch B & Synthesis agent:** [`packages/agents/element_definitions.py`](../../packages/agents/element_definitions.py) — `CaseSpecificAdaptationConfig`, `run_case_specific_adaptation(...)`, `TanimGenerationConfig`, `run_tanim_generation(...)`, `rerender_tanim_with_updated_references(...)`.
- **LangGraph workflow:** [`packages/graphs/tanim_generation_workflow.py`](../../packages/graphs/tanim_generation_workflow.py) — `prepare_target_context` → `resolve_historical_general_definition` → `resolve_case_specific_adaptation` → `validate_branch_results` → `synthesize_tanim` → `resolve_unsur_references` → `validate_tanim` → `human_review` (interrupt/resume supporting `approve`, `edit_and_approve`, `revise`, `reject`).

---

## 7. Independent Branch Caching, Persistence & Human Review

- **Workbench cache stages** (`WorkbenchCacheStore`):
  - `tanim_historical_general_def_v1` — keyed by target identity, terminology hash, historical selection hash, exclusions, model/prompt config. Changing BBF text/images or reference numbers does **not** invalidate Branch A.
  - `tanim_case_specific_adaptation_v1` — keyed by target identity, source document/image SHA-256 fingerprints, approved element hierarchy, analysis hash, modality, `include_search_report`, model/prompt config. Changing historical selections or reference numbers does **not** invalidate Branch B.
  - `tanim_final_synthesis_v1` — keyed by effective Branch A/B content hashes, terminology notes, revision feedback, model/prompt config. Changing a reference number deterministically re-renders drafts with **0 LLM calls** and marks impacted `ApprovedTanimRecord`s `needs_renewed_review=True`.
- **Incremental disk persistence** (`evaluations/developer_workbench/state_store/<session_id>/tanim_generation/`): `reference_mappings.json`, `historical_general_defs/`, `case_specific_adaptations/`, `generated_tanims/`, `reviews_and_approvals.json`, each keeping timestamped/run-ID history copies.
- **Original vs. human-edited separation:** `ApprovedTanimRecord` retains `original_general_definition_text`, `original_case_specific_adaptation_text`, `original_synthesized_tanim_with_ids`, and `original_generated_tanim` separately from `final_approved_tanim`.

---

## 8. Developer Workbench & Minimal Experiment Lab

- **Stage 11 (`apps/developer_workbench/pages/tanim_generation_view.py`):** Enabled in `WORKFLOW_STAGES` (Stages 12–13 remain planned/disabled). Includes Overview table, Reference Number Mapping editor, shared/per-branch model & modality configuration, Prompt Studio Registry viewer, explicit run/resume/load/export controls, visually distinct Sections A (blue), B (emerald), and C (amber), human review & approval, and Mode B post-generation read-only expert `Tanım` comparison (from `TUSAŞ_Tarifname_Consolidated.xlsx`, marked `verified_exact_name` vs `unverified`).
- **Experiment Lab (`packages/evaluation/tanim_generation_benchmark.py` + `benchmark_lab_view.py` tab):** Supports `case_specific_modality`, `historical_source_mode` (`aggregated_historical_only` / `direct_historical_tanim`), `architecture_mode` (`strict_two_branch` / `mixed_context_comparison`), independent/shared models & prompts, measured engineering metrics only (never fabricated P/R/F1 or accuracy), explicit `authorized_remote=True` guard, and saved run comparison.

---

## 9. Verification Status & Regression Results

| Check | Status | Details |
| :--- | :--- | :--- |
| Implementation | **Implemented** | All schemas, prompts, agents, LangGraph workflow, caching, persistence, Workbench Stage 11, Experiment Lab tab |
| Unit & Mocked E2E Tests | **Mock-Tested (`209 / 209` PASS)** | `68` workbench (incl. 12 comprehensive Phase 4.3 tests) + `69` evaluation + `58` rag + `14` graphs |
| Headless UI Import Check | **PASS** | `tanim_generation_view`, `benchmark_lab_view`, and `app` import cleanly |
| Live LLM End-to-End Run (`P0485`) | **PENDING** | Not executed automatically; no saved session or Stage 9 `selected_historical_definitions.json` exists yet on disk (`state_store/sess-701933c0/` contains only `element_retrieval/E01.json`) |
| Human Review | **PENDING** | Awaits live generation |
| Expert Validation | **PENDING** | Awaits patent-expert review |

### Exact Instructions to Generate the First Real `Tanım`

1. Start PostgreSQL and (if using remote embeddings/reranker) ensure configured endpoints are reachable.
2. Launch the Developer Workbench locally:
   ```powershell
   .venv\Scripts\streamlit.exe run apps/developer_workbench/app.py
   ```
3. **Stage 1–3 (`Mode B — P0485`):** Upload permitted pre-drafting files (BBF + images, optional Araştırma Raporu), run/load Invention Analysis, and approve Unsurlar with stable IDs (`E01`, `E02`, `E03`, ...). Verify anti-leakage excludes `patent_id = 201`.
4. **Stage 6–7:** Run Patent-Level Retrieval once (verified corpus hash) and optionally select shared patent scope.
5. **Stage 8–9:** Run Element-Level Retrieval (`v2` per-Unsur) for one target (e.g., `E02` or `E01`) and explicitly select relevant historical `Tanım` records (confirm `selected_historical_definitions.json` is saved).
6. **Stage 11 (`Tanım Generation`):**
   - Select the target Unsur.
   - Verify reference number mapping (or leave unresolved to use temporary `[E02]` placeholders).
   - Confirm provider/model compliance with confidentiality rules and check the authorization box.
   - Click **Run Missing Stages** (or run Branch A, Branch B, and Final Synthesis individually).
   - Inspect Sections A, B, and C, review deterministic validation warnings/errors, optionally edit, and explicitly click **Approve** or **Edit & Approve**.
   - Click **Save Session** in Experiment History to persist and reload later without re-running LLMs.

---

## 10. Known Limitations & Deferred Optimization Roadmap

### Known Limitations
- Live LLM generation against `P0485` has not yet been executed because v2 Stage 9 historical selections and explicit external transmission authorization are pending.
- Deterministic validation verifies structural schema, source isolation, verbatim quotes, and reference IDs, **not** semantic or legal correctness.
- Scanned PDFs without text layers require manual transcripts or attached images (no OCR).

### Deferred (Out of Scope for Phase 4.3 MVP)
- Query Enrichment & HyDE.
- New embedding generation or additional retrieval representations.
- BM25 tuning, retrieval algorithm optimization, or large-scale reranking experiments.
- Advanced LLM Critic (`Stage 12` / `packages/agents/critic.py`).
- Full autonomous multi-Unsur orchestration (future on-demand per-Unsur flow reusing shared patent retrieval scope).
- İstem Generation (`Stage 13` / `packages/agents/claims.py`).
