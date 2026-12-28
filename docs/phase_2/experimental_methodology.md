# Phase 2 Experimental Methodology

This document defines the controlled experimental protocol used across all four real-model evaluations (**Experiments A–D**) in ARIES Phase 2.

---

## 1. Experiment Matrix (Controlled vs. Manipulated Variables)

| Dimension | Experiment A (Phase 2.2 / 2.2.1) | Experiment B (Phase 2.3) | Experiment C (Phase 2.4) | Experiment D (Phase 2.5) |
|---|---|---|---|---|
| **Dataset Split** | Development (`n=3`) | Development (`n=3`) | Development (`n=3`) | **Held-out (`n=2`)** |
| **Patents** | `P0257`, `P0485`, `P0271` | `P0257`, `P0485`, `P0271` | `P0257`, `P0485`, `P0271` | `P0209`, `P0262` |
| **Provider / Model** | OpenAI `gpt-6.1-terra` | OpenAI `gpt-6.1-terra` | OpenAI `gpt-6.1-terra` | OpenAI `gpt-6.1-terra` |
| **Reasoning Effort** | `medium` | `medium` | `medium` | `medium` |
| **Max Output Tokens** | Uncapped / API default | Uncapped / API default | Uncapped / API default | Uncapped / API default |
| **Temperature** | Omitted (reasoning active) | Omitted (reasoning active) | Omitted (reasoning active) | Omitted (reasoning active) |
| **API / Privacy** | Responses API, `store=False`, `callbacks=[]` | Same | Same | Same |
| **Retries / Timeout** | `max_retries=2`, `timeout=120s` | Same | Same | Same |
| **LLM Calls / Patent** | 2 (`analysis` + `extract`) | 2 (`analysis` + `extract`) | 2 (`analysis` + `extract`) | 2 (`analysis` + `extract`) |
| **Input Modality** | Text-only | **Text + 21 images** | Text + 21 images | Text + 12 images |
| **Image Detail** | N/A | `high` | `high` | `high` |
| **Prompt Version** | `v1` | `v1` | **`v2`** | `v2` (frozen) |
| **Prompt SHA-256** | `42f1184d…c33` | `42f1184d…c33` | `213129b7…d10` | `213129b7…d10` |
| **Primary Variable Changed** | Baseline | **Modality (images added)** | **Prompt (`v1 → v2`)** | **Unseen data (generalization)** |

*(Full SHA-256 hashes are recorded in [prompt_engineering.md](prompt_engineering.md).)*

---

## 2. Model Input & Technical Image Preparation

### Pre-Drafting Input Policy

Only genuine pre-drafting materials available before the patent attorney finalized the specification were submitted to the LLM:
- Original Invention Disclosure Forms (BBF `.docx` or verbatim transcripts of scanned/PDF BBFs).
- Pre-drafting inventor meeting notes and Q&A documents (with emails and 11-digit IDs masked by `_mask_pii_line`).
- Raw, unnumbered pre-drafting engineering diagrams, ray traces, and CAD screenshots.

### Image Curation & Exclusion Criteria

Every included image was hashed (`SHA-256`), measured, assigned a stable `image_id`, and linked to its parent `document_id` and `source_location`:
- **Excluded assets:** Corporate logos, `.emf` icon graphics, exact SHA-256 duplicates, near-duplicate viewpoints, generic non-invention diagrams, prior-art reference hangar photographs, personal signature regions (cropped out via Pillow where embedded on a technical page), and post-drafting/callout-annotated figures.
- **Image Parity (Experiments B vs. C):** Verified programmatically by `verify_input_parity()` — all **21 `(patent_id, image_id, sha256)` tuples** (`P0257`: 9, `P0485`: 8, `P0271`: 4) were identical between Experiments B and C.
- **Source Text Hashes:** Recorded inside `run_metadata.json` (`source_text_hashes` in Phase 2.5) and the frozen held-out manifest (`heldout_dataset_manifest_v1.json`).

---

## 3. Dataset Separation, Frozen Manifest & Anti-Leakage Guards

### Development vs. Held-out Independence

- **Development (`DEVELOPMENT_PATENT_IDS`):** `P0257`, `P0485`, `P0271` (used during Prompt `v1` and `v2` design; **not** independent validation).
- **Held-out (`HELDOUT_PATENT_IDS`):** `P0209`, `P0262` — verified zero hits in `packages/prompts/` and `data/evaluation/prepared/` prior to Experiment D. Exhaustively selected from the only two unseen patent folders available in `data/evaluation/` (no performance-based filtering).
- **Frozen Manifest (`load_dataset_manifest`):** Enforces strict disjointness and zero duplicates between development and held-out sets; copied verbatim into the Experiment D output directory (`dataset_manifest.json`).

### Runtime Anti-Leakage Controls

`assert_allowed_model_input_path()` in `packages/evaluation/unsur_cases.py` checks **both** `normalize_turkish(path)` and ASCII `.lower()` (preventing Turkish `I → ı` bypasses) and blocks forbidden markers including:
- `application_as_filed`, `tarifname`, `search_results`, `araştırma raporu`, `_raporu`, `consolidated`, `expert_elements`, `expert_references`, `pekill`, `patent_images`, `unsurlu`, and `_enes_`.

Additional isolation guarantees:
- Independent `InMemorySaver` checkpointer and unique `thread_id` per patent per run.
- Workflow stops at the `review_elements` interrupt; expert references are **never** fed back as revision feedback.
- Explicit `--authorize-external-api` flag required before transmitting any local patent documents or images to OpenAI.

---

## 4. Independent Expert Reference Preparation

Expert ground-truth Unsur lists were extracted verbatim from completed filed patent specifications (`application_as_filed.pdf`) and consolidated reference tables (stored locally in gitignored `data/evaluation/prepared/expert_references.json`), preserving:
- Original Turkish nomenclature and reference numbers/letters.
- Explicit parent-child hierarchy where numbered hierarchically (e.g., `P0257`, `P0271`, `P0262`).
- Zero LLM involvement in generating or modifying reference labels.

---

## 5. Matching, Source Availability & Evidence Validation Methodology

### A. Deterministic Normalized Exact Match (`unsur_comparison.py`)

Uses Turkish-aware normalization (`normalize_turkish`: Unicode NFC, Turkish-safe lowercasing preserving `i`/`ı`, whitespace collapsing) with **strict global 1-to-1 matching**. Conservative semantic match candidates and granularity pairs are surfaced separately for review and never counted as exact TPs.

### B. Contextual Semantic Adjudication (`semantic_review.py`)

Each expert element and every AI element is evaluated against source documents, images, and (for evaluation only) the filed specification using an **11-category taxonomy**:

- **Strict Semantic TP Categories (1-to-1 only):**
  1. `EXACT_MATCH` — identical normalized terminology.
  2. `SEMANTIC_EQUIVALENT` — equivalent Turkish technical terminology for the same element.
  3. `ABSTRACTION_DIFFERENCE` — more specific or more general name **only** when technical identity is clearly preserved.
- **Non-TP Expert Outcome Categories:**
  4. `PARTIAL_MATCH` — concept partially captured without a key structural/role distinction.
  5. `GRANULARITY_DIFFERENCE` — one-to-many / many-to-one structural decomposition or merging difference.
  6. `EXCLUDED_BY_AI` — concept recognized by the AI but explicitly placed in `excluded_concepts`.
  7. `MISSING_FROM_AI` — unextracted expert element.
  8. `UNCERTAIN` — requires patent-expert resolution.
- **Additional AI Element Categories:**
  9. `ADDITIONAL_SUPPORTED_ELEMENT` — absent from expert list, genuinely supported by pre-drafting sources.
  10. `ADDITIONAL_REDUNDANT_ELEMENT` — unnecessarily duplicates or over-splits another element.
  11. `UNSUPPORTED_ELEMENT` — cannot be supported by pre-drafting sources (potential hallucination).

**Strict 1-to-1 Invariants (Programmatically Enforced):**
- Each expert reference and each AI `element_id` may contribute to **at most one** TP.
- `PARTIAL_MATCH`, `GRANULARITY_DIFFERENCE`, `EXCLUDED_BY_AI`, `MISSING_FROM_AI`, and `UNCERTAIN` are forbidden from setting `strict_semantic_tp=True`.
- 100% of expert elements and 100% of AI elements must be accounted for.
- `EXACT_MATCH` count must equal the automated baseline exact-match TP count.

### C. Source Availability Classification

Every expert element is labeled based on actual pre-drafting inputs:
- `explicitly_in_source_text`
- `inferable_from_text`
- `combined_text_and_visual` *(added explicitly in Phase 2.5)*
- `image_only`
- `final_spec_only` (introduced during attorney drafting; unavailable in model inputs)
- `uncertain`

Reported Recall subsets use explicit denominators without replacing overall Recall:
- **Overall Recall:** `TP / total_expert_elements`
- **Text-Available Recall:** `TP_text / (explicitly_in_source_text + inferable_from_text + combined_text_and_visual)`
- **All Source-Available Recall:** `TP_source / (text_available + image_only)`
- **`image_only` Recall:** `TP_img / image_only`

### D. Mechanical Citation Verification vs. Semantic Support

- **Mechanical checks (`unsur_comparison.py`):** Verifies `document_id` exists, `image_id` exists under that `document_id`, `quote` appears in normalized source text, `source_location` is meaningful, and `parent_element_id` graph has no missing parents, self-references, or cycles.
- **Semantic support checks (`semantic_review.py`):** Separately evaluates whether the cited passage or figure actually supports the element's technical identity and role. Mechanical validity alone is **never** equated with zero hallucinations.

### E. Provisional vs. Human-Confirmed Metrics

All AI-assisted semantic adjudication manifests carry **`human_review_status = pending`**. `semantic_review.py` returns `human_confirmed_metrics = None` until every row in the patent is marked `"approved"` by a human patent expert.

---

## 6. Key Methodological Caveats

1. **Development-Set Bias:** Experiments A–C evaluate the same 3 patents (`P0257`, `P0485`, `P0271`) examined during prompt engineering; they measure iteration progress, not out-of-sample generalization.
2. **Multi-Rule Confounding:** Experiment C changed multiple Prompt `v2` rules simultaneously relative to `v1`; individual rule effects cannot be causally isolated without ablation experiments.
3. **Small Held-out Sample (`n = 2`):** Experiment D provides an honest initial generalization check on mechanical aerospace-mounting inventions, but cannot support statistically significant claims across engineering domains.
4. **LLM Stochasticity:** Each experiment reports a single primary generation run per patent (no best-of-N selection).
5. **Drafting-Process Variance:** The proportion of `final_spec_only` elements differs substantially between splits (`7.3%` in Dev vs. `28.9%` in Held-out), requiring side-by-side reporting of both overall and source-available Recall.
6. **Phase 2.6 (`Araştırma Raporu`) Addition & Provenance Guards:** Experiment E (`--include-search-report`) uses opt-in loading (`allow_search_reports=True` in `unsur_cases.py`) that strips cover PII tables and preserves strict blocking of post-drafting filings/figures. Default anti-leakage checks remain unchanged. Both Ground Truth A (Excel `all_elements`, `n=4`) and Ground Truth B (`application_as_filed.pdf`, `n=5`) are reported separately.
