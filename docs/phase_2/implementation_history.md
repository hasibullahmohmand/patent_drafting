# Phase 2 Implementation History (Phases 2.1–2.5)

This document records the chronological engineering progression of **Phase 2**, from mocked LangGraph workflow foundations to an independently evaluated multimodal Unsur Extraction pipeline.

---

## Dependencies Added Across Phase 2 (`pyproject.toml`)

| Package | Constraint | Phase Added | Purpose |
|---|---|---|---|
| `pydantic` | `>=2.12` | 2.1 | Strict domain schemas, validation, and Turkish normalization hooks. |
| `langchain-core` | `>=1.0` | 2.1 | Message abstractions (`SystemMessage`, `HumanMessage`) and runnable interfaces. |
| `langgraph` | `>=1.0` | 2.1 | `StateGraph`, `InMemorySaver`, `interrupt`, and `Command(resume=...)`. |
| `langchain-openai` | `>=1.0` | 2.2 | Official OpenAI Responses API integration (`ChatOpenAI`). |
| `pillow` | `>=11.0` | 2.3 | Image inspection, signature-area cropping, and synthetic test PNG generation. |

*(Pre-existing Phase 1 dependencies `psycopg[binary]>=3.3` and `python-dotenv>=1.2` were reused unchanged. Python runtime verified at 3.14.3.)*

---

## Chronological Phase Summary

| Phase | Objective | API Calls | Unit/Regression Tests Passing | Key Artifact Directory (local/gitignored) |
|---|---|---:|---:|---|
| **2.1** | LangGraph workflow foundation, schemas, prompt `v1`, HITL, mocked tests | 0 | 12 (`graphs`) | — |
| **2.2** | OpenAI `gpt-6.1-terra` integration & text-only baseline (`Exp A`) | 6 | 21 (`eval`+`graphs`+`rag`)* | `evaluations/unsur_extraction/phase_2_2/baseline_v1/` |
| **2.2.1** | Contextual semantic evaluation of `Exp A` | 0 | 47+ | `evaluations/unsur_extraction/phase_2_2/semantic_review_v1/` |
| **2.3** | Multimodal technical image support & `Exp B` (`v1` + 21 images) | 6 | 56 (`21+12+23`) | `evaluations/unsur_extraction/phase_2_3/multimodal_v1/` |
| **2.4** | Prompt `v2` development & 3-experiment comparison (`Exp C`) | 6 | 62 (`27+12+23`) | `evaluations/unsur_extraction/phase_2_4/multimodal_v2/` |
| **2.5** | Independent held-out evaluation (`P0209`, `P0262`, `Exp D`) | 4 | **69 (`34+12+23`)** | `evaluations/unsur_extraction/phase_2_5/heldout_multimodal_v2/` |

\* Phase 2.2 unit tests expanded `tests/unit/evaluation/` alongside existing `graphs` (12) and `rag` (23) suites; exact cumulative count reached 56 in Phase 2.3, 62 in Phase 2.4, and 69 in Phase 2.5.

---

## Phase 2.1 — LangGraph Workflow Foundation & Unsur Extraction Setup

- **Objective:** Establish minimal, maintainable LangGraph infrastructure, Pydantic schemas, versioned Turkish Prompt `v1`, configurable LLM boundary, and HITL interrupt/resume using mocked LLM responses only.
- **Key Files Created:** `packages/domain/unsur.py`, `packages/models/llms/base.py`, `packages/prompts/unsur_extraction_v1.md`, `packages/prompts/unsur_extraction.py`, `packages/agents/invention_analysis.py`, `packages/agents/element_suggestions.py`, `packages/graphs/unsur_workflow.py`, `tests/unit/graphs/test_unsur_workflow.py`.
- **Technical Decisions:**
  - Multi-document `source_documents` list rather than single `raw_document`.
  - Structural `element_type` taxonomy (`system`, `component`, `component_group`, `structural_feature`, `other`) — no novelty or claim-importance tagging.
  - `SourceEvidence` identifies `document_id`, `document_type`, `source_location`, and `quote`.
  - Support `approve`, `revise` (loops only `suggest_elements`), and `cancel` decisions via `InMemorySaver`.
  - Deferred `create_chat_model()` factory with no LLM model selected or installed.
- **Verification:** `12/12` graph and schema unit tests passed using mocked models.
- **Remaining Limitations:** No real LLM connected; `InMemorySaver` is non-persistent; text-only input.

---

## Phase 2.2 — OpenAI GPT-6.1 Terra Integration & Text-Only Baseline (Experiment A)

- **Objective:** Integrate `gpt-6.1-terra` (`reasoning_effort=medium`) through the existing `StructuredChatModel` boundary and execute a text-only baseline on development patents `P0257`, `P0485`, and `P0271`.
- **Key Files Created/Modified:** `packages/models/llms/openai_adapter.py`, `packages/models/llms/base.py`, `packages/evaluation/{unsur_cases,unsur_comparison,unsur_runner}.py`, `.env.example`, `.gitignore`, `pyproject.toml`, `tests/unit/evaluation/test_phase2_2_openai_and_evaluation.py`.
- **Problems Encountered & Fixes:**
  1. **OpenAI strict JSON Schema rejected `minLength`:** Removed `min_length=1` from string fields in `packages/domain/unsur.py` while preserving `@field_validator` non-blank checks and keeping `min_length=1` (`minItems`) on the `evidence` list.
  2. **Reasoning + `temperature` HTTP 400:** `openai_adapter.py` omits `temperature` whenever `reasoning_effort` is active (i.e., not `None` or `"none"`).
  3. **Sandbox DNS blocking (`getaddrinfo failed`):** Outbound OpenAI API calls were run outside the sandbox only after explicit project-owner authorization (`--authorize-external-api`), keeping `store=False` and `callbacks=[]`.
  4. **Scanned PDF BBF (`P0485`):** Loaded from a locally prepared verbatim text transcript (`P0485_BBF_scan_verbatim.txt`) without altering production document parsing.
  5. **Test fixture pricing tier mismatch:** Adjusted cost-estimation unit test input from `1,000,000` tokens (triggered long-context `>272K` tier) to `100,000` tokens for standard-tier verification.
- **Verification:** `6/6` API calls succeeded (`0` retries, `0` schema failures), `100%` mechanical quote verification, Exact Micro F1 `0.0526`.
- **Remaining Limitations:** Exact string matching dramatically understated semantic quality; embedded diagrams and CAD drawings were unavailable in text-only mode.

---

## Phase 2.2.1 — Detailed Contextual Semantic Evaluation

- **Objective:** Evaluate existing Experiment A outputs element-by-element without regenerating LLM outputs, distinguishing naming/abstraction differences from true misses, exclusions, and hallucinations.
- **Key Files Created:** `packages/evaluation/semantic_review.py`, `tests/unit/evaluation/test_semantic_review.py`, and local gitignored `data/evaluation/prepared/semantic_adjudication_v1.json`.
- **Problems Encountered & Fixes:** Reconciled two manually written prose counts in `_render_report_md` against programmatic totals (`19` non-exact TPs, `4` redundant AI elements, `7` supported additional AI elements) and regenerated `semantic_review_v1`.
- **Key Finding:** Strict 1-to-1 provisional semantic Micro F1 was **`0.5526`** (vs. Exact `0.0526`), with `100%` (`35/35`) source-supported AI elements. Naming/abstraction differences accounted for `19/21` non-exact TPs, and `7` expert elements were explicitly placed in `excluded_concepts`.
- **Remaining Limitations:** Provisional adjudication (`human_review_status = pending`); `3` expert elements were `image_only`.

---

## Phase 2.3 — Multimodal Unsur Extraction & Evaluation (Experiment B)

- **Objective:** Add backward-compatible multimodal image input support while holding model, reasoning effort, source text, and Prompt `v1` strictly constant (`SHA-256: 42f1184dec46e38bba49e94e84619604fa373bc696577d3c510847c6fd0a7c33`).
- **Key Files Created/Modified:** Extended `packages/domain/unsur.py` (`SourceImage`, `evidence_modality`, `image_id`, `visual_observation`), `packages/prompts/unsur_extraction.py` (`build_multimodal_human_message`), `packages/agents/invention_analysis.py`, `packages/graphs/unsur_workflow.py` (image file check, no base64 in state), `packages/evaluation/{unsur_cases,unsur_comparison,unsur_runner,semantic_review}.py`, `tests/unit/evaluation/test_phase2_3_multimodal.py`.
- **Problems Encountered & Fixes:**
  1. **Turkish locale `I → ı` anti-leakage bug:** `normalize_turkish("Patent_Images.pptx")` mapped `I` to dotless `ı`, bypassing the `"patent_images"` substring check. Fixed `assert_allowed_model_input_path` to check **both** `normalize_turkish` and ASCII `.lower()`.
  2. **PII / signature in scanned BBF (`P0485` page 4):** Cropped the bottom signature area (`crop_top_ratio=0.52`) before extracting `P0485-IMG-02`.
  3. **Duplicate/non-technical media:** Excluded logos, `.emf` icons, and exact SHA-256 duplicates, yielding **21 verified pre-drafting images** (`P0257`: 9, `P0485`: 8, `P0271`: 4).
- **Verification:** `56/56` unit/regression tests passed; `6/6` real API calls succeeded (`0` retries, `0` schema failures). Semantic Micro F1 improved from `0.5526` → **`0.6279`** (`+7.53 pp`), partial matches dropped `2 → 0`, and excluded elements dropped `7 → 4`.
- **Remaining Limitations:** Redundant AI elements rose `4 → 6`; `3` `image_only` expert elements still went unextracted.

---

## Phase 2.4 — Prompt v2 Development & Three-Experiment Comparison (Experiment C)

- **Objective:** Design a generalizable Turkish Prompt `v2` informed by Experiments A & B, freeze it before execution, keep `v1` untouched, and compare Experiments A, B, and C under identical 21-image SHA-256 parity.
- **Key Files Created/Modified:** `packages/prompts/unsur_extraction_v2.md` (`SHA-256: 213129b7a319e8de7868d63cb3ba8774a3dc169b27283e792be3af2eb424bd10`), `packages/prompts/unsur_extraction.py` (registered `"v2"`, kept default `"v1"`), `packages/evaluation/semantic_review.py` (`verify_input_parity`, `generate_three_experiment_comparison`), `tests/unit/evaluation/test_phase2_4_prompt_v2.py`.
- **Problems Encountered & Fixes:**
  1. **Test import/mock alignment:** Updated test file to import `ExpertElement` and mock `with_structured_output(schema).invoke(messages)`.
  2. **Legacy hardcoded metadata note:** Noted that `run_metadata.json` still contained a static string referencing `"Prompt v1"` inside `multimodal_formatting_note` (fixed in Phase 2.5 without rewriting Phase 2.4 artifacts).
- **Verification:** `62/62` unit/regression tests passed; `verify_input_parity()` confirmed `v1` untouched and `21/21` image SHA-256 parity. `6/6` API calls succeeded (`0` retries, `0` schema failures). Semantic Micro F1 rose `0.6279` → **`0.6747`** (`+4.68 pp`), redundant elements fell `6 → 2` (`-66.7%`), and cost fell `$0.145478` → `$0.118092` due to higher prefix caching.
- **Remaining Limitations:** One alternative-embodiment merging regression occurred on `P0257`; evaluation remained on known development examples.

---

## Phase 2.5 — Independent Held-out Evaluation (Experiment D)

- **Objective:** Evaluate the **frozen** Multimodal Prompt `v2` configuration on previously unseen patents (`P0209`, `P0262`) to measure out-of-sample generalization without modifying prompts.
- **Key Files Created/Modified:** `packages/evaluation/unsur_cases.py` (`DEVELOPMENT_PATENT_IDS`, `HELDOUT_PATENT_IDS`, `load_dataset_manifest`, `"unsurlu"` & `"_enes_"` anti-leakage markers, `P0209`/`P0262` loaders), `packages/evaluation/unsur_runner.py` (`--manifest`, `--evaluation-type`, `EXPECTED_PROMPT_V2_SHA256`, `failed_patents` tracking, `source_text_hashes`, dynamic `Prompt {prompt_version}` metadata note), `packages/evaluation/semantic_review.py` (`combined_text_and_visual` availability, `generate_development_vs_heldout_comparison`), `tests/unit/evaluation/test_phase2_5_heldout.py`.
- **Problems Encountered & Fixes:**
  1. **Sandbox network run cleanly logged failures:** Initial sandbox run recorded both patents in `failed_patents` (`OpenAIConnectionError`) instead of crashing; empty folder was removed and the authorized run executed cleanly with external network access.
  2. **Callout-annotated Q&A image exclusion (`P0209`):** Excluded `word/media/image4.png` (contained callout numbers) and `.emf` icons to prevent drafting-label leakage.
  3. **Prior-art & post-drafting image exclusion (`P0262`):** Excluded `Others/Unsurlu Görseller/`, Cobra AH-1-F hangar photos, near-duplicates `5.jpg`/`6.jpg`, and generic axis diagrams, leaving `10` verified raw CAD/BBF images.
- **Verification:** `69/69` unit/regression tests passed; `4/4` API calls succeeded (`0` retries, `0` schema failures, `0` failed patents). Exact Micro F1 reached **`0.1500`** (`+2.95 pp` vs. Dev), Semantic Precision held at **`0.6571`** (`-0.96 pp` vs. Dev), Source-available Recall held at **`0.7188`** (`-1.80 pp` vs. Dev), `image_only` Recall reached **`0.7143` (`5/7`)**, with **`0` redundant** and **`0` unsupported** AI elements.
- **Observed Edge Case:** One cross-document `combined` evidence mismatch occurred in `P0262` (`E05` combined a valid quote from `P0262-NOTES` with a valid image `P0262-IMG-02` belonging to `P0262-BBF`).
