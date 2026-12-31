# ARIES — Phase 4.2.1: Knowledge Aggregation Pilot & Evaluation Readiness

**Status:** **Readiness Verified · Live LLM Pilot BLOCKED Pending Valid v2 Selections & Explicit Authorization**  
**Target Case:** `P0485` (`E01`, `E02`, `E03`)  
**Frozen Prompt:** `packages/prompts/knowledge_aggregation_v1.md` (`v1`, unchanged)  
**Scope Boundary:** No `Tanım` Generation, no `İstem` Generation, no Prompt v1 edits, no provider/model substitution, no fabricated selections, outputs, or scores.

> [!IMPORTANT]
> **Why Live Execution Was Stopped at the Verified Readiness State**  
> Live Knowledge Aggregation against `P0485` was **NOT** executed in this phase because three mandatory prerequisites are unmet:
> 1. **No v2 per-Unsur Workbench session or retrieval records exist on disk** (`evaluations/developer_workbench/sessions/`, `state_store/`, and `cache/element_retrieval_item_v2/` are all missing; only incompatible legacy v1 caches exist).
> 2. **No Stage 9 historical `Tanım` selections (`SelectedHistoricalDefinitionRecord`) exist** for `P0485` (`E01`, `E02`, `E03`). Fabricating or silently substituting historical definitions is prohibited.
> 3. **Explicit authorization for external transmission of confidential patent material is required**, and the currently configured `.env` route (`openrouter` / `nvidia/nemotron-3.5-super-vl:free`) is a free-tier endpoint without zero-data-retention guarantees and with recent upstream HTTP `503` instability.

---

## 1. Readiness Verification (`P0485`)

### 1.1 Prerequisite Status Matrix

| Prerequisite | Status | Observed Evidence |
| :--- | :--- | :--- |
| Saved Workbench session (`sessions/`) | **MISSING** | Directory `evaluations/developer_workbench/sessions/` does not exist |
| Saved v2 per-Unsur state (`state_store/`) | **MISSING** | Directory `evaluations/developer_workbench/state_store/` does not exist |
| v2 per-Unsur retrieval cache (`cache/element_retrieval_item_v2/`) | **MISSING** | Directory absent; no `PerUnsurRetrievalRecord` persisted |
| v2 Knowledge Aggregation cache (`cache/knowledge_aggregation_packet_v1/`) | **MISSING** | Directory absent; zero completed packets exist |
| KA run artifacts (`knowledge_aggregation_runs/`) | **MISSING** | Directory absent |
| Legacy patent retrieval cache (`cache/patent_retrieval/f28882bf...json`) | **INCOMPATIBLE** | `schema_version="workbench_cache_v1"`, `corpus_snapshot_hash="unknown"`, `hybrid_rrf`, `embeddinggemma-2-hf-fp32`, `excluded_patent_ids=[201]`, `final_count=20` (saved `2026-12-29T01:15:49Z`) |
| Legacy element retrieval cache (`cache/element_retrieval/358acc0a...json`) | **INCOMPATIBLE / STALE** | See §1.2 below |
| Stage 9 `SelectedHistoricalDefinitionRecord` for `E01`/`E02`/`E03` | **MISSING** | Zero persisted selections exist on disk |
| Phase 2 `P0485` `ai_elements.json` & `invention_analysis.json` | **AVAILABLE (Local, Gitignored)** | Both `phase_2_4/multimodal_v2` (13 elements) and `phase_2_6/dev_multimodal_v2_search_report` (21 elements) exist; `expert_elements.json` remains evaluation-only |
| Mode B anti-leakage exclusions | **VERIFIED IN LEGACY CACHE & TESTS** | `excluded_patent_ids=[201]` recorded in legacy caches; enforced on fresh retrieval, RRF, reranking, cache replay, and KA input assembly |
| PostgreSQL corpus fingerprint (`127.0.0.1:5433`) | **PENDING (Offline in Sandbox)** | Unreachable from sandboxed command environment; `resolve_corpus_snapshot_hash()` safely marks cache as unverified (`"unverified"`) |
| Frozen Prompt `v1` | **VERIFIED** | `packages/prompts/knowledge_aggregation_v1.md`, `3648` chars, SHA-256 `08590cc94055870d09379d9eecc43b9a58554894fb0258dce129e485b5e8cfbe` |
| Strict JSON Schema (`ElementKnowledgeLLMOutput`) | **VERIFIED** | All 12 top-level strict-schema properties exposed |
| Configured LLM (`.env`, secrets redacted) | **CONFIGURED / RISK FLAGGED** | `provider="openrouter"`, `model="nvidia/nemotron-3.5-super-vl:free"`, `reasoning_effort="medium"`, `base_url="https://openrouter.ai/api/v1"`, `max_tokens=16000`, `timeout_seconds=180.0`, `OPENROUTER_API_KEY` set (`api_key_configured=true`) |

### 1.2 Why the Legacy v1 Element Retrieval Cache Cannot Be Reused

Inspection of `evaluations/developer_workbench/cache/element_retrieval/358acc0a73fc8adeed59600babfe712eb175a70d4c611ce5d6fec2bc6dc518f0.json` (saved `2026-12-29T01:18:47Z`) confirmed four hard incompatibilities:

1. **Monolithic name-keyed schema:** Stored under `workbench_cache_v1` with `per_element` keyed by raw names (`Kelepçe tutucu düzenek`, `Üst kelepçe tutucu`, `Alt kelepçe tutucu`) and `has_target_element_id = False`.
2. **Unverified corpus identity:** `config_snapshot.corpus_snapshot_hash = "unknown"` — refused by the v2 cache compatibility guard.
3. **Pre-fix contextual BM25 collapse:** `query_formulation = "element_plus_all_elements"` with pre-fix token deduplication produced **100% identical** top-3 rankings across all three targets:
   - Top-3 `definition_id`s: `[2299, 1871, 6396]` for every target
   - Provenances: `["both", "bm25_only", "semantic_only"]` for every target
   - BM25 scores: `[6.333906, 9.136769, None]` for every target
4. **No human/explicit Stage 9 selection:** Retrieval candidates are unreviewed; no `SelectedHistoricalDefinitionRecord` records were persisted.

### 1.3 Available Phase 2 `P0485` Inputs (Metadata Only)

No verbatim patent prose is included in this tracked document.

| Phase 2 Run | Elements | `E01` | `E02` | `E03` |
| :--- | :---: | :--- | :--- | :--- |
| `phase_2_4/multimodal_v2` | 13 (`E01`–`E13`) | `Hidrolik boru kelepçe tutucu düzeneği` (2 evidence items) | `Üst kelepçe tutucu` (1 evidence item) | `Alt kelepçe tutucu` (1 evidence item) |
| `phase_2_6/dev_multimodal_v2_search_report` | 21 (`E01`–`E21`) | `Kelepçe tutucu sistemi` (1 evidence item) | `Üst kelepçe tutucu` (1 evidence item) | `Alt kelepçe tutucu` (1 evidence item) |

---

## 2. Pilot Preparation Playbook, Prompt v1 & Output Schema

### 2.1 Exact Developer Workbench Steps to Prepare and Run the Real Pilot

Because `sessions/`, `state_store/`, and Stage 9 selections do not exist yet, execute the following steps interactively in the Developer Workbench (outside the sandbox, with PostgreSQL and authorized retrieval endpoints active):

1. **Stage 1 (Document Intake — Mode B `P0485`):** Select `P0485` permitted input files only (BBF, Search Report, Meeting Notes if applicable). Confirm anti-leakage excludes `patent_id = 201` (and any resolved duplicates) and keeps expert final documents evaluation-only.
2. **Stage 2 (Invention Analysis) & Stage 3 (Unsur Extraction & Review):** Load the chosen Phase 2 run or run extraction, review, and approve the element list preserving stable IDs `E01`, `E02`, `E03` (avoid silently altering names between runs).
3. **Stage 6 (Patent-Level Retrieval) & Stage 7 (Patent Selection):** Run once with a verified PostgreSQL corpus snapshot hash (not `"unknown"`). Select the shared historical patent scope (or explicitly choose global retrieval).
4. **Stage 8 (Element-Level Retrieval — v2 Per-Unsur):**
   - Select `E01`, `E02`, `E03`.
   - Use either `target_only` (baseline) or `weighted_target_context` (`bm25_contextual_v2`) so rankings are genuinely target-specific rather than collapsed.
   - Verify each target persists under `state_store/<session_id>/element_retrieval/` with `target_element_id`, `corpus_snapshot_hash != "unverified"`, complete `historical_patent_all_elements`, and `excluded_patent_ids`.
5. **Stage 9 (Historical `Tanım` Selection):** Independently inspect and select historical `Tanım` records for `E01`, `E02`, and `E03` (recommended pilot start: 3–5 relevant historical definitions per target). Confirm persistence in `state_store/<session_id>/selections/`.
6. **Confirm Authorization & LLM Confidentiality Policy:** Before checking the transmission authorization box in Stage 10, confirm that the selected provider/model complies with TUSAŞ confidentiality requirements (avoid sending confidential patent material to non-ZDR free-tier endpoints without explicit owner approval).
7. **Stage 10 (Single-Target Pilot First):** Select **one** ready target (recommended: `E02 — Üst kelepçe tutucu` or `E01`), keep Prompt `v1` unchanged, verify input preparation summary (token estimate, included/omitted historical definitions), check the authorization box, and run **one** live KA operation.
8. **Review Single-Target Output:** Export the CSV/JSON review rubric directly from Stage 10 (§5), inspect all 9 categories and deterministic provenance checks, and complete human review before expanding.
9. **Expand to Three Targets (`E01`, `E02`, `E03`):** Run only the remaining two targets (reusing the cached first target with `0` extra LLM calls) and verify strict target isolation across all three packets.

### 2.2 Frozen Prompt `v1` & Strict Output Schema

- **Prompt Path:** `packages/prompts/knowledge_aggregation_v1.md` (unmodified)
- **Prompt Version:** `v1`
- **Character Count:** `3648`
- **SHA-256:** `08590cc94055870d09379d9eecc43b9a58554894fb0258dce129e485b5e8cfbe`
- **Estimated System Prompt Tokens:** `1043` (conservative `ceil(chars / 3.5)` Turkish estimate)
- **Strict JSON Schema Top-Level Properties (12):**
  `target_element_id`, `target_element_name`, `source_references`, `invention_facts`, `historical_technical_knowledge`, `technical_terminology`, `functional_patterns`, `structural_patterns`, `definition_writing_patterns`, `applicability_assessments`, `non_transferable_details`, `uncertainties`.

### 2.3 Actual Pilot Outputs

**PENDING** — Not executed due to the verified blockers listed above. No synthetic output is presented as a real pilot result.

---

## 3. Per-Category Inspection Protocol

When the live pilot executes, inspect each of the 9 categories separately:

| # | Category | Key Inspection Focus | Deterministic Check vs Human Check |
| :---: | :--- | :--- | :--- |
| 1 | `invention_facts` | Supported solely by permitted new-invention docs; no historical facts smuggled in | Deterministic: ref ID membership & quote match. Human: factual correctness & non-overclaiming |
| 2 | `historical_technical_knowledge` | Epistemic status correctly separates isolated observation vs multi-example pattern (never CGK) | Deterministic: `supporting_definition_ids` in selected set. Human: technical soundness |
| 3 | `technical_terminology` | Useful Turkish patent nouns, functional expressions, and valid synonyms | Deterministic: optional ref membership. Human: domain accuracy & non-conflation |
| 4 | `functional_patterns` | Proper separation of `confirmed_in_new_invention`, `historically_observed_possible`, `not_established_for_new_invention` | Deterministic: ref IDs. Human: confirmation label calibration |
| 5 | `structural_patterns` | Connections, interfaces, relative positioning clearly distinguished from invention facts | Deterministic: ref IDs. Human: risk of structural hallucination |
| 6 | `definition_writing_patterns` | Framing/abstraction observations only — must NOT draft a final `Tanım` or copy long passages | Deterministic: `supporting_definition_ids`. Human: usefulness & non-copying |
| 7 | `applicability_assessments` | Calibrated rationale mapping historical items to the new invention | Deterministic: ref membership. Human: `overclaimed` / `underclaimed` errors |
| 8 | `non_transferable_details` | Flags historical dimensions, materials, shapes, extra components, parameters | Deterministic: `historical_definition_ids`. Human: completeness against historical text |
| 9 | `uncertainties` | Captures missing evidence, ambiguity, or conflicts instead of guessing | Deterministic: related refs. Human: missed gaps & over-flagging |

---

## 4. Detected Problems & Limitations

1. **Missing v2 Workbench Session & Selections (`P0485`):** No `state_store/` or `sessions/` directory exists; only legacy v1 caches remain from pre-refinement runs.
2. **Legacy Contextual BM25 Collapse:** Legacy cache `358acc0a...json` produced identical top-3 rankings `[2299, 1871, 6396]` for all 3 targets. Resolved in code by Pre-Phase 4.1 (`weighted_target_context` / `bm25_contextual_v2`), but **not yet re-run** on live PostgreSQL + embeddings for `P0485`.
3. **LLM Privacy & Reliability Risk (`.env`):** Current config targets `openrouter` / `nvidia/nemotron-3.5-super-vl:free`. This free-tier endpoint is not a zero-data-retention route for confidential patent disclosures and previously raised `OpenAIAPIError: 503 - Provider returned error`.
4. **UI Gaps Found & Fixed During Phase 4.2.1 Verification:**
   - `knowledge_aggregation_view.py` header showed `Stage 8` instead of `Stage 10` (fixed to match `WORKFLOW_STAGES`).
   - `knowledge_aggregation_service.py` error message referenced `Stage 7` instead of `Stage 9` (fixed).
   - `invention_facts` was missing from Tab 4 and only visible inside raw JSON Tab 11 (fixed: Tab 4 is now `"4. Facts & Hist. Knowledge"` displaying both `invention_facts` and `historical_technical_knowledge`).
   - No one-click rubric export existed in the UI (fixed: added `Export Review Rubric (CSV)` and `Export Review Rubric (JSON)` download buttons).
5. **Sandbox Isolation:** PostgreSQL (`127.0.0.1:5433`) is unreachable inside the standard sandbox, so live corpus fingerprint verification must run from the host environment.

---

## 5. Proposed Human Semantic Evaluation Methodology (8-Dimension Rubric)

Implemented in [knowledge_review_rubric.py](file:///c:/Users/anisa/patent_drafting/packages/evaluation/knowledge_review_rubric.py) (`rubric_version = "ka_semantic_review_rubric_v1"`).

| # | Dimension Key | Allowed Values | Evaluation Question |
| :---: | :--- | :--- | :--- |
| 1 | `source_groundedness` | `grounded` \| `partially_grounded` \| `ungrounded` \| `not_applicable` | Is the assertion supported by the cited permitted document or historical `Tanım`? |
| 2 | `technical_relevance` | `high` \| `medium` \| `low` \| `irrelevant` | Is the item technically relevant to the target Unsur in this invention? |
| 3 | `technical_correctness` | `correct` \| `partially_correct` \| `incorrect` \| `unverifiable` | Is the technical statement accurate (requires human/expert judgment)? |
| 4 | `applicability_judgment` | `appropriate` \| `overclaimed` \| `underclaimed` \| `inapplicable` | Is the applicability status calibrated to the invention evidence? |
| 5 | `source_attribution_quality` | `accurate` \| `incomplete` \| `misattributed` \| `missing` | Do ref IDs, doc IDs, historical def IDs, and quotes attribute the claim accurately? |
| 6 | `redundancy_flag` | `unique` \| `minor_overlap` \| `redundant_duplicate` | Does the item add distinct value or repeat another item in the packet? |
| 7 | `unsupported_historical_transfer` | `none` \| `subtle_transfer` \| `clear_unsupported_transfer` | Does a historical dimension, material, or mechanism leak in as an invention fact? |
| 8 | `tanim_generation_usefulness` | `high` \| `medium` \| `low` \| `harmful_or_misleading` | How useful (or risky) is this item for future per-Unsur `Tanım` Generation? |

- **Strict Boundary:** Every row keeps `automated_deterministic_check` (provenance/citation check from `validation_report` ONLY), `proposed_automated_assessment` (non-authoritative triage hint), and `human_decision` (`pending` | `accept` | `revise` | `reject`, initialized to `pending`), `reviewer_role` (`pending` | `developer` | `domain_expert`), and `reviewer_notes` in separate columns.
- **No Precision / Recall / F1 Without Ground Truth:** `summarize_human_review_sheet()` explicitly omits `precision`, `recall`, and `f1` and carries `EVALUATION_DISCLAIMER` stating that no accuracy claim may be made without an independently reviewed ground truth.
- **Excel Compatibility:** CSV exports use UTF-8-SIG (`\ufeff` BOM) to preserve Turkish characters (`ç, ğ, ı, İ, ö, ş, ü`) when opened in Microsoft Excel.

---

## 6. Saved Artifact Paths

### Tracked Code, Templates & Documentation
- Rubric module: [knowledge_review_rubric.py](file:///c:/Users/anisa/patent_drafting/packages/evaluation/knowledge_review_rubric.py)
- Blank non-confidential CSV template: [phase_4_2_1_semantic_review_rubric_template.csv](file:///c:/Users/anisa/patent_drafting/docs/phase_4/templates/phase_4_2_1_semantic_review_rubric_template.csv)
- Blank non-confidential JSON template: [phase_4_2_1_semantic_review_rubric_template.json](file:///c:/Users/anisa/patent_drafting/docs/phase_4/templates/phase_4_2_1_semantic_review_rubric_template.json)
- Updated Workbench UI: [knowledge_aggregation_view.py](file:///c:/Users/anisa/patent_drafting/apps/developer_workbench/pages/knowledge_aggregation_view.py)
- Updated KA service: [knowledge_aggregation_service.py](file:///c:/Users/anisa/patent_drafting/apps/developer_workbench/services/knowledge_aggregation_service.py)
- Automated verification suite: [test_phase421_pilot_readiness.py](file:///c:/Users/anisa/patent_drafting/tests/unit/workbench/test_phase421_pilot_readiness.py)

### Local Gitignored Runtime Artifact Locations (Created Upon Live Run)
- `evaluations/developer_workbench/state_store/<session_id>/knowledge_packets/<target_element_id>.json`
- `evaluations/developer_workbench/state_store/<session_id>/knowledge_reviews.json`
- `evaluations/developer_workbench/cache/knowledge_aggregation_packet_v1/<cache_key>.json`
- `evaluations/developer_workbench/knowledge_aggregation_runs/<packet_run_id>/<target_element_id>/{manifest,selected_historical_evidence,knowledge_packet,validation_report,trace_events}.json`

---

## 7. Measured & Estimated Telemetry

| Metric | Value | Basis |
| :--- | :---: | :--- |
| Prompt `v1` system prompt | `~1,043` tokens (`3,648` chars) | Measured locally via `estimate_tokens()` (`chars / 3.5`) |
| `phase_2_4/multimodal_v2` `invention_analysis.json` | `~497` tokens | Measured locally |
| `phase_2_4/multimodal_v2` `ai_elements.json` (13 elements) | `~3,155` tokens | Measured locally |
| `phase_2_6/dev_multimodal_v2_search_report` `invention_analysis.json` | `~558` tokens | Measured locally |
| `phase_2_6/dev_multimodal_v2_search_report` `ai_elements.json` (21 elements) | `~4,858` tokens | Measured locally |
| Live pilot input / output tokens | **PENDING** | Live run blocked |
| Live pilot latency (s) | **PENDING** | Live run blocked |
| Live pilot cost (USD) | **PENDING** | Live run blocked (`:free` model would report `$0.00` only if actually executed) |

---

## 8. Developer Workbench & Offline Replay Verification Results

| Item | Result | Verification Method |
| :--- | :---: | :--- |
| Stage numbering consistency (`Stage 10` / `Stage 9`) | **VERIFIED (Fixed)** | Automated test + source inspection |
| Per-target inputs, historical refs, prompt, schema display | **VERIFIED** | Code review of 12-tab inspector (`knowledge_aggregation_view.py`) |
| All 9 knowledge categories displayed (incl. `invention_facts`) | **VERIFIED (Fixed)** | Tab 4 now renders both `invention_facts` and `historical_technical_knowledge` |
| Validation report, source refs, JSON output, cache status, telemetry | **VERIFIED** | Code review + unit tests |
| Separate human review annotations (packet never mutated) | **VERIFIED** | Existing Phase 4.1 unit tests + `add_knowledge_review_annotation` |
| One-click CSV/JSON rubric export (`utf-8-sig` BOM) | **VERIFIED** | `test_semantic_review_rubric_all_categories_and_roundtrip_exports` |
| Offline replay of 3 targets (`E01`/`E02`/`E03`) with **0 LLM calls** | **VERIFIED** | `test_offline_replay_three_targets_zero_llm_calls_and_isolation` using `_SentinelLLM` |
| Blocked execution when historical selections missing | **VERIFIED** | `test_real_p0485_phase2_artifacts_block_cleanly_without_selections` |
| Live interactive browser rendering on real `P0485` session | **PENDING** | Blocked until v2 `P0485` session & selections are created |

---

## 9. Prompt `v1` Refinement Recommendation

**Keep Prompt `v1` frozen and unmodified.**  
There is no empirical evidence yet from a live `P0485` output to justify changing `packages/prompts/knowledge_aggregation_v1.md`. Only after executing the real 1-target + 3-target `P0485` pilot and scoring items under the 8-dimension human rubric should any changes be tested as a new version (e.g., `v2`) without overwriting `v1`.

---

## 10. Readiness Recommendation for Further KA Experiments & Future `Tanım` Generation

- **Evaluation & Workbench Infrastructure:** **READY.** Per-Unsur orchestration, independent caching, provenance validation, offline replay, Stage 10 inspector, and the 8-dimension CSV/JSON review rubric are implemented and verified.
- **Large KA Experiments (Experiment Lab):** **HOLD** until a real `P0485` 1-target + 3-target pilot completes and passes human rubric inspection.
- **Phase 4.2 `Tanım` Generation:** **NOT YET READY — HOLD.** Proceed only after:
  1. Valid v2 `P0485` per-Unsur retrieval (with verified PostgreSQL corpus snapshot hash and non-collapsed contextual BM25) and Stage 9 selections are persisted.
  2. An authorized, privacy-compliant, reliable structured-output LLM endpoint is confirmed.
  3. The real `P0485` single-target pilot and 3-target expansion (`E01`, `E02`, `E03`) are executed, exported via the rubric, and reviewed by a developer/domain expert.
