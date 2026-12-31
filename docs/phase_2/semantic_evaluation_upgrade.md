# Semantic Unsur Evaluation Upgrade (Developer Workbench & Experiment Lab)

> **Scope note:** This upgrade is strictly **evaluation-only**. It does **not** modify `unsur_extraction_v1.md`, `unsur_extraction_v2.md`, `knowledge_aggregation_v1.md`, Invention Analysis, Unsur Extraction Agent behavior, LangGraph extraction workflow, PostgreSQL schemas/embeddings, retrieval pipelines, or the Phase 4.3 two-branch Tanım Generation architecture.

---

## 1. Original Comparison Problems & Root-Cause Audit

On P0257 comparisons in Developer Workbench, valid or plausible AI-extracted elements were misclassified (e.g., `Flanş` / `Somun` / `Kanal` marked `Missing`, `Hazne` aligned to `Hazne mahfazası` instead of `Yağ toplama haznesi`, `Kanatçık` aligned to `Akış basınçlandırma elemanı` instead of `Sabit akış yönlendirme kanatçığı`).

Three concrete root causes were identified:

1. **Exact whitespace-token subset failed on Turkish morphology** (`packages/evaluation/unsur_comparison.py`): `_is_granularity_pair` and `_is_semantic_candidate` compared raw normalized whitespace tokens, failing on Turkish possessive/voicing suffixes (`flanşı != flanş`, `somunu != somun`, `kanalı != kanal`, `kanatçığı != kanatçık`).
2. **Greedy first-match assignment in AI-list order** (`packages/evaluation/unsur_comparison.py`): iterating AI elements in order and stopping on the first match allowed earlier modifier-overlap elements (e.g., `Hazne mahfazası`) to steal an expert head-noun match (`Hazne`) from a stronger later candidate (`Yağ toplama haznesi`).
3. **Static overlay reuse & mutable single-attempt state** (`apps/developer_workbench/services/extraction_service.py`, `state/session_state.py`): pre-baked Phase 2.4 adjudication overlays could be misaligned with new extraction attempts' IDs/counts, and repeated extractions overwrote `session.original_ai_extraction` with no immutable `attempt_id` or Attempt A vs Attempt B comparator.

---

## 2. New Two-Layer Evaluation Architecture

```mermaid
flowchart TB
    ATT["Immutable Extraction Attempt\n(raw_extraction + content/source hashes + prompt SHA-256)"]
    GT["Selected Ground Truth\nGT-A (Excel, 19 elems) OR GT-B (Tarifname, 20 elems)\nNEVER mixed"]
    EXACT["Layer A — Normalized Exact Match\nTurkish NFC, casefold, whitespace/punctuation\nNO synonyms"]
    ST1["Stage 1 — Full-Pair Signal Generator\nEvaluates ALL (expert, AI) pairs\nTurkish head-noun stem, consonant-skeleton,\nmerged_terms/alternatives, evidence overlap"]
    ST2["Stage 2 — Global 1-to-1 Alignment\nPure-Python exact Hungarian (Kuhn-Munkres)\nUnmatched zero-weight slack allowed"]
    ADJ["Adjudication Mode\n1. deterministic_local (0 LLM calls)\n2. llm_assisted (Turkish prompt v1, explicit opt-in)\n3. human_confirmed overlay"]
    MET["Separate Metric Panels\nExact PRF | Provisional Semantic PRF | Human-Confirmed PRF\n+ Source-Available Recall (extra) & Source Groundedness"]
    CACHE["Independent Evaluation Cache\n11-dimension key (output, GT, source, prompt,\nschema, model, algorithm, taxonomy, protocol)"]

    ATT --> EXACT
    GT --> EXACT
    ATT --> ST1
    GT --> ST1
    ST1 --> ADJ
    ADJ --> ST2
    ST2 --> MET
    ADJ --> CACHE
```

---

## 3. Exact vs Strict Semantic Matching & 10-Class Taxonomy

- **Layer A — Normalized Exact Match:** deterministic Turkish normalization only; zero synonym substitution.
- **Layer B — Strict Semantic Match (`semantic_taxonomy_10class_v1`):**

| Category | Counts as Strict TP? | Meaning |
|---|---|---|
| `EXACT_MATCH` | Yes | Same technical entity, same normalized name |
| `SEMANTIC_EQUIVALENT` | Yes | Different names describing the same technical entity |
| `IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE` | Yes | More specific/general wording for the same technical entity |
| `PARTIAL_MATCH` | No | Only part of the expert concept is represented |
| `GRANULARITY_DIFFERENCE` | No | One-to-many split or many-to-one merge |
| `MISSING` | No | No sufficiently supported AI counterpart |
| `ADDITIONAL_SUPPORTED` | No (separate groundedness) | Supported in source docs, absent from expert list |
| `ADDITIONAL_REDUNDANT` | No | Duplicates/unnecessarily splits another extracted element |
| `UNSUPPORTED` | No | Lacks adequate verification in supplied source docs |
| `UNCERTAIN` | No | Insufficient evidence for a reliable decision |

Legacy Phase 2 labels (`EXACT`, `SEMANTIC_EQUIVALENCE`, `MISSING_FROM_AI`, etc.) are explicitly mapped via `map_legacy_category` for full backward compatibility.

### Turkish Morphological Signal Fixes (General Rules Only — Zero Hardcoded Pairs)

- **Removed bare `-nı/-ni/-nu/-nü`** from `_TR_POSSESSIVE_PLURAL_SUFFIXES` (retaining `-sını/-sini/-sunu/-sünü`, `-sı/-si/-su/-sü`, `-ları/-leri/-lar/-ler`, `-ı/-i/-u/-ü`) so consonant-final `-n` nouns preserve their root (`somunu -> somun`, `pistonu -> piston`).
- **Generic multi-word head-only guard:** when both names have ≥ 2 content tokens, share only the head noun, and have zero overlapping modifier stems, `deterministic_local` marks the pair `UNCERTAIN` (`is_strict_tp=False`) instead of guessing equivalence.

---

## 4. Metric Formulas, Denominators & Status Separation

For both Exact and Strict Semantic layers:

- `FP = ai_count - TP`
- `FN = expert_count - TP`
- `Precision = TP / (TP + FP)` (`N/A` if denominator is `0`)
- `Recall = TP / (TP + FN)` (`N/A` if denominator is `0`)
- `F1 = 2 * Precision * Recall / (Precision + Recall)` (`N/A` if denominator is `0`)

Every metric panel displays visible denominators (e.g., `45.0% (9/20)`), plus explanatory tooltips.

Three strictly separate statuses:

1. **Exact deterministic metrics** — always computed offline.
2. **Provisional strict semantic metrics** — labeled `"Provisional — automated semantic assessment"`.
3. **Human-confirmed strict semantic metrics** — remain `null` / `N/A` until every expert and additional AI row is explicitly approved.

`Source-Available Recall` is reported strictly as an **additional** metric and never replaces overall expert-list Recall. `F1` is never labeled generic accuracy, and true negatives are never invented.

---

## 5. Ground-Truth Separation & Anti-Leakage Protections

- **GT-A** (`data/processed/TUSAŞ_Tarifname_Consolidated.xlsx`, 0-indexed sheet `0`) and **GT-B** (`data/evaluation/prepared/expert_references.json`) are loaded with distinct hashes and **never mixed** into a single denominator.
- **Mode A (New Invention):** hides expert reference metrics unless an independent reference list is supplied.
- **Mode B (Completed Case):** enables evaluation-only comparison while keeping all patent exclusion rules active.
- **One-way boundary:** expert references never enter Invention Analysis, Unsur Extraction, retrieval, Knowledge Aggregation, Branch A/B, or Tanım Generation.
- **Versioned Turkish evaluation prompt:** `packages/prompts/unsur_semantic_evaluation_v1.md` is frozen; custom prompt experiments require a distinct version name.

---

## 6. Immutable Attempt History, Caching & Attempt A vs B Comparison

- **`apps/developer_workbench/services/evaluation_store.py`** persists every extraction execution as an immutable `ExtractionAttemptRecord` under gitignored `evaluations/developer_workbench/extraction_attempts/`.
- Post-HITL approved `Tüm Unsurlar` lists are stored in `post_hitl_approved_elements` / `post_hitl_exact_metrics_by_gt` separately — primary metrics always measure raw unedited AI output.
- Semantic evaluations cache under stage `unsur_semantic_eval_v1` using an **11-dimension key**: extraction content hash, attempt ID, GT version & hash, source context hash, evaluation prompt hash, schema version (`unsur_semantic_eval_v1`), evaluator provider/model, evaluator settings, alignment version (`global_hungarian_1to1_v1`), taxonomy version (`semantic_taxonomy_10class_v1`), and metric protocol (`strict_1to1_prf_v1`).
- **Attempt A vs B comparison** flags comparability warnings whenever source documents, modalities, models, or prompt versions differ, and produces a 19-row metric delta table plus full element-level diff.
- **Multi-case aggregation** (`aggregate_semantic_evaluations`) keeps **Dev vs Held-out** and **Provisional vs Human-Confirmed** strictly separate.

---

## 7. Sanitized Offline P0257 Diagnostic (Zero LLM Calls)

Executed offline using `deterministic_local` mode (provisional, **NOT** LLM-assisted or human-confirmed) against the two persisted P0257 runs in `evaluations/developer_workbench/cache/unsur_workflow_hitl/` (with `source_documents=[]`, so source-groundedness is unverified in this offline snapshot):

| Cached Run | AI Count | GT Version | Exact P / R / F1 | Provisional Semantic P / R / F1 (deterministic_local) |
|---|---|---|---|---|
| `155855219a` | 21 | GT-B (20) | 4.8% (1/21) / 5.0% (1/20) / 4.9% | 42.9% (9/21) / 45.0% (9/20) / 43.9% |
| `155855219a` | 21 | GT-A (19) | 4.8% (1/21) / 5.3% (1/19) / 5.0% | 42.9% (9/21) / 47.4% (9/19) / 45.0% |
| `dbdb6ff8a6` | 23 | GT-B (20) | 4.3% (1/23) / 5.0% (1/20) / 4.7% | 39.1% (9/23) / 45.0% (9/20) / 41.9% |
| `dbdb6ff8a6` | 23 | GT-A (19) | 4.3% (1/23) / 5.3% (1/19) / 4.8% | 39.1% (9/23) / 47.4% (9/19) / 42.9% |

Key resolution checks (deterministic provisional, zero hardcoded pairs):
- Single-head-noun abstractions matched cleanly: `Flanş -> Bağlantı flanşı`, `Somun -> Kilit somunu` / `Kilitleme somunu`, `Kanal -> Akış yönlendirme kanalı`, `Kanatçık -> Sabit akış yönlendirme kanatçığı`, `Pompa -> Yağlama pompası`.
- Global 1-to-1 prevented greedy steals: `Hazne -> Yağ toplama haznesi` (score 0.99) beat `Hazne mahfazası` (0.40/0.39).
- Orthographic equivalence detected: `Ana mahfaza -> Ana muhafaza` (0.93).
- Generic head-noun false positives blocked: `Akışkan tahliye sistemi` did **not** match `Güç aktarım sistemi`; `Transmisyon grubu` did **not** match `O-ring grubu`; `Ana şaft` did **not** match `Pompa giriş mili`; `Kanal açıklığı` did **not** match `Ana muhafaza açıklığı`.
- Pure-synonym pairs with no shared stem remain unmatched in `deterministic_local` mode and require explicit **`llm_assisted`** adjudication or **Human Semantic Review**.

---

## 8. Frozen Prompt Integrity Verification

- `packages/prompts/unsur_extraction_v1.md`: `7a79fa4e427b755ced21992394fc1d65ea24dbff594e2318766caa27609ef530` (**unchanged**)
- `packages/prompts/unsur_extraction_v2.md`: `eff0c76836131ac8ec15c77d220ba4529ad641a175a8e2167a954f30ad3876f2` (**unchanged**)
- `packages/prompts/knowledge_aggregation_v1.md` (stripped UTF-8): `08590cc94055870d9379d9eecc43b9a58554894fb0258dce129e485b5e8cfbe` (**unchanged**)

---

## 9. How to Run Manually from Developer Workbench

1. Start Workbench: `.venv\Scripts\streamlit.exe run apps/developer_workbench/app.py`.
2. Open **Stage 1 — Document Intake** and load a completed case (e.g., `P0257`).
3. Open **Stage 3 — Unsur Extraction & Review**:
   - Use **Saved Extraction Attempts** to load any prior immutable attempt offline (0 LLM calls), or run a new extraction (each run registers a new immutable `attempt_id`).
   - Open the **`Semantic Evaluation (GT-A / GT-B)`** tab.
   - Select **GT-B** or **GT-A** (never mixed) and **`deterministic_local`** (offline) or **`llm_assisted`** (check the explicit authorization box first).
   - Click **▶ Evaluate Semantic Matches**, inspect competing candidates and source quotes, and apply any corrections in **Human Semantic Review & Correction** (separate from operational HITL approval).
   - Click **Export CSV / JSON** to save sanitized reports.
4. Open **Benchmark Lab → Unsur Evaluation Lab (Attempt A vs B)** to compare any two saved attempts and view Dev vs Held-out aggregate summaries.

---

## 10. Known Limitations

- Live **`llm_assisted`** semantic adjudication has **not** been executed in this session (requires explicit user authorization and configured API key).
- Visual verification is **not** claimed when `images_available_to_evaluator=False`.
- Pure lexical/morphological matching in `deterministic_local` mode cannot prove cross-root Turkish synonyms (`boşluk` ↔ `hacim`, `transmisyon` ↔ `güç aktarım`).
- Automated semantic assessments are always provisional until reviewed and approved by a human domain expert.

---

## 11. Files Created & Modified

**Created:**
- `packages/prompts/unsur_semantic_evaluation_v1.md`
- `packages/prompts/unsur_semantic_evaluation.py`
- `packages/evaluation/semantic_evaluator.py`
- `apps/developer_workbench/services/evaluation_store.py`
- `tests/unit/evaluation/test_semantic_evaluation_upgrade.py`
- `docs/phase_2/semantic_evaluation_upgrade.md`

**Modified:**
- `packages/prompts/__init__.py`
- `packages/evaluation/__init__.py`
- `apps/developer_workbench/services/metrics_glossary.py`
- `apps/developer_workbench/state/session_state.py`
- `apps/developer_workbench/services/architecture_catalog.py`
- `apps/developer_workbench/components/expert_comparison_panel.py`
- `apps/developer_workbench/pages/extraction_view.py`
- `apps/developer_workbench/pages/benchmark_lab_view.py`
- `docs/developer_workbench.md`
