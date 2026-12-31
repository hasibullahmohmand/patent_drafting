# Phase 2 System Architecture

This document describes the implemented **Phase 2** architecture of the ARIES Patent Drafting Assistant MVP, grounded in the repository source code (`packages/domain/`, `packages/models/llms/`, `packages/prompts/`, `packages/agents/`, `packages/graphs/`, and `packages/evaluation/`).

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    subgraph Inputs["Pre-Drafting Inputs (Multi-Document, Multimodal)"]
        D["SourceDocument list\n(BBF, inventor_notes, metadata)"]
        I["SourceImage metadata\n(local_path, mime_type, figure_label)"]
        D --> I
    end

    subgraph Workflow["LangGraph StateGraph (packages/graphs/unsur_workflow.py)"]
        S((START)) --> N1["document_intake\n(Pydantic validation, NFC + whitespace,\nunique IDs, image file check)"]
        N1 --> N2["invention_analysis\n(run_invention_analysis)"]
        N2 --> N3["suggest_elements\n(run_element_suggestions,\nversioned Turkish prompt v1/v2)"]
        N3 --> N4["review_elements\n(HITL interrupt payload)"]
        N4 -->|approve| E1((END))
        N4 -->|revise + feedback| N3
        N4 -->|cancel| E2((END))
    end

    subgraph LLM["Provider-Independent LLM Boundary (packages/models/llms/)"]
        P["StructuredChatModel Protocol\ncreate_chat_model(LLMConfig)"]
        O["OpenAIStructuredChatModel\n(use_responses_api=True, store=False,\ncallbacks=[], reasoning_effort=medium)"]
        API["OpenAI Responses API\ngpt-6.1-terra\n(strict json_schema + telemetry)"]
        P --> O --> API
    end

    subgraph Eval["Offline Evaluation Pipeline (packages/evaluation/)"]
        EC["unsur_cases.py\n(anti-leakage guards,\nmanifest & image prep)"]
        ER["unsur_runner.py\n(isolated thread_id per patent,\ncost/latency/hash logging)"]
        CM["unsur_comparison.py\n(exact match, 1-to-1,\nmechanical citation checks)"]
        SR["semantic_review.py\n(contextual semantic adjudication,\nF1/F2, Dev vs. Held-out)"]
        EX["Independent Expert Reference\n(isolated from LLM runtime)"]
        EC --> ER --> CM --> SR
        EX --> CM
        EX --> SR
    end

    Inputs --> N1
    N2 -.-> P
    N3 -.-> P
    N4 -.->|"Command(resume=ElementReviewDecision)"| HITL["Patent Expert\n(Approve / Revise / Cancel)"]
    HITL -.-> N4
    ER -.-> Workflow
```

*Note:* During evaluation runs (`unsur_runner.py`), execution stops cleanly at the `review_elements` interrupt so the unmodified initial AI candidate list is captured before any human feedback.

---

## 2. LangGraph StateGraph & Control Flow

Implemented in `packages/graphs/unsur_workflow.py` (`build_unsur_workflow`).

### Graph State (`UnsurWorkflowState`)

A JSON-serializable `TypedDict(total=False)` shared across nodes (no binary image bytes or base64 payloads are stored inside graph state or checkpoints):

| Field | Type | Purpose |
|---|---|---|
| `project_id` | `str` | Project or patent evaluation identifier. |
| `source_documents` | `list[dict[str, Any]]` | Raw multi-document input payloads. |
| `normalized_documents` | `list[dict[str, Any]]` | Validated documents after NFC and whitespace normalization. |
| `invention_analysis` | `dict[str, Any]` | Serialized `InventionAnalysisResult`. |
| `prompt_version` | `str` | Active prompt identifier (`"v1"` or `"v2"`). |
| `suggested_elements` | `dict[str, Any]` | Serialized `UnsurExtractionResult`. |
| `revision_count` | `int` | Incremented each time `suggest_elements` executes. |
| `review_status` | `Literal["pending","approved","revise_requested","cancelled"]` | Routing state written after resume. |
| `review_feedback` | `str \| None` | Optional human feedback passed back to `suggest_elements` on revision. |
| `approved_elements` | `list[dict[str, Any]]` | Final approved `ExtractedElement` dictionaries (or inline overrides). |

### Nodes & Conditional Routing

1. **`document_intake` (`_document_intake`):** Validates at least one `SourceDocument`, checks unique `document_id` and global `image_id` values, verifies every `SourceImage.local_path` exists on disk, and applies Unicode NFC + whitespace cleanup (`collapse_whitespace`). Does **not** perform PDF parsing or OCR.
2. **`invention_analysis` (`invention_analysis_node`):** Calls `run_invention_analysis(documents, llm)` (`packages/agents/invention_analysis.py`) with the original multimodal documents to return a structured `InventionAnalysisResult`.
3. **`suggest_elements` (`suggest_elements_node`):** Calls `run_element_suggestions(documents, llm, invention_analysis=..., review_feedback=..., prompt_version=...)` (`packages/agents/element_suggestions.py`). On revision loops, it re-runs **only** `suggest_elements`, preserving `invention_analysis`.
4. **`review_elements` (`review_elements_node`):** Builds a pure, side-effect-free review payload containing `project_id`, `revision_count`, `prompt_version`, `invention_analysis`, `suggested_elements`, and `allowed_actions=["approve","revise","cancel"]`, then calls LangGraph `interrupt(review_payload)`. On `Command(resume=...)`, validates the payload as `ElementReviewDecision` and routes via `route_after_review`:
   - `approve` → persists either `decision.approved_elements` (inline expert edits) or `suggested_elements["elements"]`, transitions to `END`.
   - `revise` → persists `review_feedback`, clears `approved_elements`, loops back to `suggest_elements`.
   - `cancel` → clears `approved_elements`, transitions to `END`.

### Checkpointing Limitation

`build_unsur_workflow` defaults to LangGraph's **`InMemorySaver`** checkpointer. This supports deterministic MVP unit tests and single-process interrupt/resume, but checkpoints **do not survive process restarts** and are unsuitable for multi-worker production deployment. Persistent checkpointing (e.g., `PostgresSaver`) is intentionally deferred to a later phase.

---

## 3. Domain Schemas (Pydantic v2)

Implemented in `packages/domain/unsur.py`. Every schema enforces strict validation via `@field_validator` / `@model_validator` rather than JSON Schema `minLength` on string fields (required for OpenAI strict `json_schema` mode compatibility).

| Schema | Key Fields & Validation Invariants |
|---|---|
| `SourceImage` | `image_id`, `document_id`, `source_location`, `figure_label`, `mime_type` (`png\|jpeg\|webp\|gif`), `local_path`, optional `width`/`height`. Non-blank enforcement; zero base64 in state. |
| `SourceDocument` | `document_id`, `document_type`, `text`, optional `title`, `metadata`, `images: list[SourceImage]`. Verifies each attached image matches `self.document_id` and has a unique `image_id`. |
| `SourceEvidence` | `document_id`, `document_type`, `source_location`, `evidence_modality` (`text\|visual\|combined`, default `"text"`), optional `quote`, `image_id`, `visual_observation`. Enforces: `text` requires `quote`; `visual` requires `image_id` + `visual_observation`; `combined` requires all three. |
| `ExtractedElement` | `element_id`, `canonical_name`, `canonical_name_norm` (auto-populated via `normalize_turkish`), `element_type` (`system\|component\|component_group\|structural_feature\|other`), `parent_element_id`, `merged_terms`, `alternatives`, `technical_role`, `evidence` (`min_length=1`). |
| `ExcludedConcept` | `term`, `reason`, optional `evidence`. Captures audit rationale for excluded candidates (e.g., prior art, bare materials, pure properties). |
| `UnsurExtractionResult` | `elements`, `excluded_concepts`, `extraction_notes`. Validates unique `element_id`s, valid `parent_element_id` targets, no self-references, and **cycle-free** parent chains. |
| `InventionAnalysisResult` | `invention_summary`, `technical_problem`, `technical_solution`, optional `prior_art_summary`, `bbf_group_headings_detected`. |
| `ElementReviewDecision` | `action` (`approve\|revise\|cancel`), optional `feedback`, optional `approved_elements` for inline expert edits. |

*Design choice:* Elements are classified structurally by `element_type` rather than by novelty or claim importance (`core_component` / `auxiliary_component` / `known_component` were deliberately rejected in Phase 2.1).

---

## 4. Provider-Independent LLM Layer & GPT-6.1 Terra Adapter

### Abstraction (`packages/models/llms/base.py`)

- **`LLMConfig`:** Frozen dataclass loaded from `.env` via `load_llm_config()` (reusing `packages/rag/database/connection.py:load_env`). Supports `LLM_PROVIDER`, `LLM_MODEL`, `LLM_REASONING_EFFORT`, `LLM_BASE_URL`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT_SECONDS` (default `120.0`), `LLM_MAX_RETRIES` (default `2`), `LLM_STORE` (default `False`), and `LLM_USE_RESPONSES_API` (default `True`).
- **`StructuredChatModel` & `StructuredRunnable`:** Minimal `Protocol` matching LangChain's `with_structured_output(schema).invoke(messages)`. Prevents coupling agents or workflow nodes to any specific vendor SDK.
- **`create_chat_model(config)`:** Explicit factory without silent fallback. Currently implements `"openai"`; other providers raise `NotImplementedError`.
- **`LLMCallRecord`:** Per-call telemetry record capturing `requested_model`, `returned_model`, `schema_name`, `reasoning_effort`, `input_tokens`, `output_tokens`, `cached_input_tokens`, `reasoning_tokens`, `latency_seconds`, `retry_count`, `validation_failures`, `estimated_cost_usd`, and `pricing_tier`.

### OpenAI Adapter (`packages/models/llms/openai_adapter.py`)

- Uses `langchain_openai.ChatOpenAI` with **Responses API** (`use_responses_api=True`), `store=False`, `callbacks=[]` (disables external LangSmith/callback tracing), and `SecretStr` wrapping `OPENAI_API_KEY` (never logged or printed).
- Defaults to model `gpt-6.1-terra` and `reasoning={"effort": "medium"}`. Omits `temperature` whenever reasoning is active (OpenAI rejects sampling parameters when reasoning effort ≠ `"none"`).
- Uses native strict `json_schema` structured outputs with `include_raw=True`, validating returned objects via Pydantic `model_validate`.
- Cost estimator (`estimate_openai_cost`) applies GPT-6.1 Terra rates without double-counting reasoning tokens (already included in `output_tokens`):
  - **Standard tier** (`input_tokens <= 272,000`): `$1.00`/1M input, `$0.05`/1M cached input, `$5.00`/1M output.
  - **Long-context tier** (`input_tokens > 272,000`): `$2.00`/1M input, `$0.05`/1M cached input, `$7.50`/1M output.

---

## 5. Multimodal Message Construction & Prompt Loader

Implemented in `packages/prompts/unsur_extraction.py` and `packages/agents/invention_analysis.py`:

- **`_PROMPT_REGISTRY`:** Registers versioned Turkish system prompts (`"v1"` default for backward compatibility, `"v2"` selectable independently).
- **`build_multimodal_human_message(...)`:**
  - When no `SourceDocument` carries images, returns a plain-string `HumanMessage` (preserving exact Phase 2.2 text-only parity).
  - When images are present, appends `_VISUAL_EVIDENCE_FORMAT_NOTE` (schema-formatting instructions only—never altering extraction rules), lazily reads image bytes from `SourceImage.local_path`, base64-encodes them, and emits tagged `[GÖRSEL <image_id> | document_id=... | source_location=... | figure_label=...]` captions paired with `{"type": "image_url", "image_url": {"url": "data:<mime>;base64,...", "detail": "high"}}`.
- Both `invention_analysis` and `suggest_elements` receive the same original text and images (2 LLM calls per patent, no separate OCR or captioning model).

---

## 6. Evaluation Pipeline (`packages/evaluation/`)

| Module | Responsibility |
|---|---|
| `unsur_cases.py` | Anti-leakage path guard (`assert_allowed_model_input_path`), manifest disjointness check (`load_dataset_manifest`), DOCX XML extraction (skipping `mc:Fallback` and separating text boxes), PII masking (emails, 11-digit IDs), technical image extraction & SHA-256 inventory, strict separation of `DEVELOPMENT_PATENT_IDS` (`P0257`, `P0485`, `P0271`) and `HELDOUT_PATENT_IDS` (`P0209`, `P0262`). |
| `unsur_runner.py` | CLI runner requiring explicit `--authorize-external-api`. Supports `--all`, `--patent`, and `--manifest`, verifies frozen prompt SHA-256 hashes (`v1` & `v2`), runs each patent in an isolated `InMemorySaver` session with a unique `thread_id`, records `failed_patents` and `source_text_hashes`, and writes JSON/Markdown/UTF-8-SIG CSV artifacts without overwriting prior runs. |
| `unsur_comparison.py` | Deterministic Turkish-normalized exact matching (global 1-to-1), duplicate detection, conservative unreviewed semantic match candidates, granularity heuristics, mechanical quote/document/image verification, AI/expert hierarchy checks, and micro/macro P/R/F1. |
| `semantic_review.py` | Enforces strict 1-to-1 TP invariants over contextual semantic adjudication manifests, tracks `human_review_status = pending`, computes Metrics A–E, modality-specific Recall subsets (`text_available`, `source_available`, `image_only`), three-experiment comparisons (Phase 2.4), and Dev vs. Held-out comparisons (Phase 2.5). |

---

## 7. Implemented (Phase 2) vs. Planned (Phase 3+)

| Capability | Status | Location / Notes |
|---|---|---|
| PostgreSQL + pgvector schema & 91,840 embeddings | **Implemented (Phase 1, preserved)** | `packages/rag/`, `deploy/` |
| LangGraph `StateGraph` + multi-doc state + HITL | **Implemented (Phase 2.1)** | `packages/graphs/unsur_workflow.py` |
| OpenAI `gpt-6.1-terra` Responses API + telemetry | **Implemented (Phase 2.2)** | `packages/models/llms/openai_adapter.py` |
| Multimodal technical image inputs & visual evidence | **Implemented (Phase 2.3)** | `packages/domain/unsur.py`, `unsur_extraction.py` |
| Versioned Turkish prompts `v1` & `v2` + parity checks | **Implemented (Phase 2.1 / 2.4)** | `packages/prompts/` |
| Offline exact + semantic evaluation & anti-leakage | **Implemented (Phase 2.2–2.5)** | `packages/evaluation/` |
| Persistent `PostgresSaver` checkpointing | **Planned (Phase 3+)** | Currently `InMemorySaver` only |
| Runtime embedding generation & hybrid RAG retrieval | **Planned (Phase 3)** | Connect approved Unsur lists to pgvector |
| `Tanım` generation, `Claim` drafting & specification | **Planned (Phase 3+)** | Not started in Phase 2 |
| Local/alternative LLM adapters (Ollama / vLLM) | **Planned (future)** | Plugs into `StructuredChatModel` |
| Web frontend (`apps/web`) & FastAPI API (`apps/api`) | **Planned (future)** | Core package remains UI-independent |
