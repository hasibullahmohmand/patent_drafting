# Phase 2 Architectural & Product Decision Records (ADRs)

Each record distinguishes **Observed Facts**, **Experimental Findings**, **Hypotheses**, and **Current Status** to preserve full engineering and academic traceability.

---

## ADR-01 — LangGraph `StateGraph` Instead of a Single Stateless LLM Call
- **Decision:** Orchestrate Unsur extraction using a typed LangGraph `StateGraph` with explicit nodes and HITL interrupt/resume.
- **Alternatives:** Single stateless prompt script; autonomous multi-agent loop with reflection/critique.
- **Advantages:** Clean separation of validation, analysis, extraction, and human review; native revision loops re-running only `suggest_elements`; checkpoint-ready state.
- **Disadvantages:** Slightly more boilerplate than a one-shot call.
- **Status:** Accepted & Implemented (Phase 2.1).

## ADR-02 — Provider-Independent `StructuredChatModel` Abstraction
- **Decision:** Isolate agents and graph nodes behind a minimal `Protocol` (`with_structured_output(schema).invoke(messages)`) and `create_chat_model(LLMConfig)` without silent fallback.
- **Alternatives:** Direct OpenAI SDK calls inside nodes; heavy multi-provider registry framework.
- **Advantages:** Enables future local/on-premise adapters (Ollama, vLLM) for confidential patent workloads without modifying workflow logic.
- **Disadvantages:** Minor adapter wrapper layer.
- **Status:** Accepted & Implemented (Phase 2.1–2.2).

## ADR-03 — OpenAI GPT-6.1 Terra as Initial Generative Model
- **Decision:** Use `gpt-6.1-terra` (`reasoning_effort=medium`, Responses API, `store=False`, tracing disabled) for Phase 2 baseline and held-out evaluations.
- **Alternatives:** Installing/running local LLMs during Phase 2; using non-reasoning models.
- **Advantages:** Native strict `json_schema` structured outputs, high-detail multimodal reasoning, low latency (~69s/patent), and low cost (`$0.03–$0.05`/patent).
- **Disadvantages:** Requires explicit external-data authorization for confidential TUSAŞ documents.
- **Observed Fact:** `22/22` real API calls succeeded with `0` retries and `0` schema validation failures.
- **Status:** Accepted for Phase 2 MVP; local/enterprise model option preserved via ADR-02.

## ADR-04 — Native Pydantic Structured Outputs
- **Decision:** Enforce strict `json_schema` structured outputs validated into Pydantic v2 models (`InventionAnalysisResult`, `UnsurExtractionResult`) rather than free-text JSON parsing.
- **Alternatives:** Regex/prompt-based JSON extraction with fallback parsing.
- **Advantages:** Guarantees unique `element_id`s, valid `element_type` enums, required evidence fields, and cycle-free parent hierarchies.
- **Disadvantages:** Required removing `minLength` on string fields for OpenAI strict schema compatibility (replaced by `@field_validator` checks).
- **Status:** Accepted & Implemented (Phase 2.1–2.2).

## ADR-05 — Two-Step Architecture (`invention_analysis` → `suggest_elements`)
- **Decision:** Preserve separate invention-analysis and element-extraction LLM calls (2 calls per patent).
- **Alternatives:** Single combined extraction call; 3+ calls adding LLM-judge/reflection steps.
- **Advantages:** Supplies structured technical problem/solution and prior-art context to extraction; prevents re-running analysis on HITL revision loops.
- **Disadvantages:** Doubles base input-token attachments in multimodal mode (mitigated partially by prefix caching).
- **Status:** Accepted & Implemented (Phase 2.1–2.5).

## ADR-06 — Multimodal Input (Text + Original Pre-Drafting Images)
- **Decision:** Pass original verified technical drawings/CAD/schematics directly to both LLM nodes at `detail="high"` without an intermediate OCR or captioning model.
- **Alternatives:** Text-only extraction; separate vision/captioning agent summarizing images to text.
- **Advantages:** Experimental Finding — lifted Dev Semantic Micro F1 **`0.5526 → 0.6279` (`+7.53 pp`)** under unchanged Prompt `v1` (Exp A → B), and enabled **`5/7` (`71.4%`) `image_only` Recall** on unseen CAD drawings in Exp D.
- **Disadvantages:** Increases input tokens (`~4×` on Dev) and API cost; requires careful image provenance/PII filtering.
- **Status:** Accepted & Implemented (Phase 2.3–2.5).

## ADR-07 — Versioned Turkish Runtime Prompts
- **Decision:** Store immutable versioned prompt files (`unsur_extraction_v1.md`, `unsur_extraction_v2.md`) tracked by SHA-256 inside `_PROMPT_REGISTRY`, keeping `"v1"` as the backward-compatible default.
- **Alternatives:** Overwriting a single prompt file in place.
- **Advantages:** Preserves full reproducibility of earlier experiments (Experiments A–D remain independently rerunnable).
- **Disadvantages:** Slight registry bookkeeping.
- **Status:** Accepted & Implemented (Phase 2.1 / 2.4).

## ADR-08 — Contextual Semantic Evaluation Alongside Exact Match
- **Decision:** Evaluate both deterministic normalized exact match and strict 1-to-1 contextual semantic alignment (Metrics A–E), keeping provisional and human-confirmed results strictly separated.
- **Alternatives:** Exact string matching alone; unvalidated LLM-as-a-judge scoring.
- **Advantages:** Observed Fact — exact matching alone (`F1 = 0.0526` in Exp A) conflates valid patent-naming variation with extraction failure; semantic adjudication revealed `19/21` non-exact TPs represented identical technical elements.
- **Disadvantages:** Requires careful human-expert review of `semantic_review.csv` before becoming ground truth.
- **Status:** Accepted & Implemented (Phase 2.2.1–2.5).

## ADR-09 — Strict Development vs. Held-out Separation
- **Decision:** Isolate `P0257`, `P0485`, `P0271` (development) from `P0209`, `P0262` (held-out) via frozen manifests and automated anti-leakage checks.
- **Alternatives:** Reporting metrics only on iteratively tuned examples.
- **Advantages:** Experimental Finding — exposed the true drafting-stage gap (`28.9%` `final_spec_only` in held-out vs. `7.3%` in Dev) while confirming source-available generalization (`0.7188` vs. `0.7368`).
- **Disadvantages:** Only 2 eligible unseen patents existed in the local dataset.
- **Status:** Accepted & Implemented (Phase 2.5).

## ADR-10 — Source-Available Recall as a Companion Metric
- **Decision:** Report overall expert-reference Recall alongside explicit-denominator Text-Available, All-Source-Available, and `image_only` Recall subsets.
- **Alternatives:** Reporting only overall Recall (penalizes extraction for elements added later during patent drafting).
- **Advantages:** Separates genuine extraction failures from information missing in pre-drafting disclosures.
- **Disadvantages:** Never replaces overall Recall; requires transparent availability auditing.
- **Status:** Accepted & Implemented (Phase 2.2.1–2.5).

## ADR-11 — HITL Product Design: High-Recall Assistant Under Expert Control
- **Decision:** ARIES is designed as a **patent drafting assistant**, *not* an autonomous patent expert. The system prioritizes **high-recall, evidence-grounded Unsur candidate generation**, leaving selection, abstraction, merging, and final sign-off to the patent expert via HITL review.
- **Rationale (5 Candidate Classes):**
  1. *Expert-matched elements* — core true positives.
  2. *Additional technically supported candidates* — **not extraction errors**, even when they reduce Precision against a single expert's final list (different attorneys validly number different sub-components, and Phase 2 observed `100%` source support on additional items across all 4 experiments).
  3. *Uncertain candidates* — flagged in `extraction_notes` for expert judgment.
  4. *Redundant elements* — unnecessary splits/duplicates to minimize (`6 → 2 → 0` across Exp B→C→D).
  5. *Unsupported elements* — hallucinations to eliminate strictly (`0` observed across all 4 experiments).
- **Proposed Future User-Study Metrics (NOT Yet Measured):**
  - **F2-score** (computed offline today as a Recall-weighted diagnostic; target operational metric once expert-validated).
  - **Expert acceptance rate** (`accepted / proposed` candidates).
  - **Source-supported proposal rate** (verified semantically by experts).
  - **Expert review time** (minutes per patent disclosure vs. manual drafting).
  - **Manual additions required** (elements added by expert post-review).
  - **Candidate redundancy rate** (candidates merged or discarded as duplicates).
- **Status:** Accepted Product Principle; user-study metrics remain **future evaluation requirements**.

## ADR-12 — Freezing Prompt v2 Before Independent Held-out Testing
- **Decision:** Freeze `unsur_extraction_v2.md` (`SHA-256: 213129b7…d10`) before executing Experiment D and forbid modifying it between cases.
- **Advantages:** Prevents subtle test-set overfitting and keeps held-out metrics scientifically credible.
- **Status:** Accepted & Enforced (Phase 2.4–2.5).

## ADR-13 — Deferring Prompt v3
- **Decision:** Do **not** develop Prompt `v3` from the `n=2` mechanical held-out sample.
- **Rationale (Hypothesis):** Held-out Precision (`0.6571`), Source-available Recall (`0.7188`), `0` redundant elements, and `0` hallucinations suggest Prompt `v2` is already well-calibrated. Iterating further on 2 mechanical patents risks overfitting; remaining terminology gaps are better addressed by RAG lookup against historical TUSAŞ terms.
- **Status:** Accepted (revisit only after broader multi-domain held-out data or Phase 3 RAG results).

## ADR-14 — Deferring RAG Integration Until Standalone Extraction Was Validated
- **Decision:** Keep Phase 1 PostgreSQL/pgvector schema, 91,840 embeddings, and `packages/rag/` untouched throughout Phase 2.
- **Advantages:** Isolated standalone LLM + prompt + multimodal extraction performance cleanly before introducing retrieval variables, ranking noise, or database dependencies.
- **Status:** Accepted & Preserved; RAG integration is now unlocked for **Phase 3**.

## ADR-15 — Structural `element_type` Over Novelty Classification
- **Decision:** Classify elements strictly structurally (`system`, `component`, `component_group`, `structural_feature`, `other`) rather than `core_component`/`auxiliary_component`/`known_component`.
- **Advantages:** Avoids premature novelty judgments before prior-art search and patent-expert review.
- **Status:** Accepted & Implemented (Phase 2.1).
