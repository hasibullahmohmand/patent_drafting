# Phase 3.2 — Ground Truth Dataset Preparation and Pure Semantic Retrieval Benchmark

Phase 3.2 establishes a reproducible pure semantic retrieval benchmark (`semantic_baseline_v1`) over the ARIES PostgreSQL + `pgvector` corpus for all **three active embedding models**, covering both **patent-level** (`all_elements`) and **element-level** (`name_only`) retrieval using Exact KNN cosine distance. No BM25, hybrid fusion, RRF, cross-encoder reranking, HNSW/IVFFlat indexes, or vector regeneration were introduced.

> [!IMPORTANT]
> **Provisional vs. Human-Confirmed Status:** All relevance-based metrics reported below are **PROVISIONAL** (`human_review_status="pending"`, `judgment_source="ai_assisted_contextual_assessment"`). Human-confirmed metrics remain **`n/a`** until authorized domain experts adjudicate and import the blinded review CSVs (`import-review`). Recall values are **pooled Recall** over the judged candidate pool, not exhaustive corpus Recall.

---

## 1. Verified Database & Active Model Inventory

Verified via read-only queries against `postgresql://127.0.0.1:5433/patent_rag` before and after Phase 3.2 execution (zero schema or vector modifications):

| Entity | Count | Snapshot Match |
| --- | ---: | --- |
| `patents` | `352` | Exact match |
| `patent_elements` | `5,796` | Exact match |
| `element_definitions` | `9,184` | Exact match |
| `element_synonyms` | `0` | Exact match |
| `embedding_models` | `6` (`3` active) | Exact match |
| `embedding_representations` | `7` | Exact match |
| `definition_embeddings` | `137,760` | Exact match |
| `patent_embeddings` | `2,112` | Exact match |

### Active Embedding Models & NVIDIA L4 GPU Compatibility Verification

Executed against the live remote Google Colab **NVIDIA L4 GPU** service (`device="cuda"`, `failed_models={}`, `health_latency=0.39s`). Stored-vector compatibility was revalidated directly against PostgreSQL vectors (`sample_size=3` per representation):

| DB `id` | Model Key | HF Model ID | Dims | Quant | `all_elements` Mean Cos Sim | `name_only` Mean Cos Sim | Self-Retrieval Sanity (3/3) |
| ---: | --- | --- | ---: | --- | ---: | ---: | --- |
| `7` | `qwen3-embedding-0.6b-hf-fp16` | `Qwen/Qwen3-Embedding-0.6B` | `1024` | `fp16` | **`0.999996`** | **`0.999995`** | 3/3 Rank-#1 HIT (`0.711–0.776`) |
| `9` | `patentsberta-fp16` | `AI-Growth-Lab/PatentSBERTa` | `768` | `fp16` | **`0.999999`** | **`0.999999`** | 3/3 Rank-#1 HIT (`0.999999`) |
| `10` | `embeddinggemma-2-hf-fp32` | `google/embeddinggemma-2` | `768` | `fp32` | **`1.000000`** | **`1.000000`** | 3/3 Rank-#1 HIT (`0.961–0.968`) |

*(Self-retrieval checks are kept strictly separate from benchmark metrics. Asymmetric query instructions yield self-similarity `< 1.0` for Qwen3 and EmbeddingGemma-2, whereas symmetric PatentSBERTa yields `0.999999`.)*

### CPU-to-GPU Cache Resume Validation

Before switching mid-run from CPU to the NVIDIA L4 GPU runtime, 124 vectors were already cached (`100` `patentsberta-fp16`, `24` `embeddinggemma-2-hf-fp32`). Re-embedding sampled cached queries on the L4 GPU confirmed exact numerical compatibility:

- `patentsberta-fp16`: `cos_sim = 0.999999` (`max_abs_diff = 0.000162–0.000257`) → **reused all 100 cached entries**.
- `embeddinggemma-2-hf-fp32`: `cos_sim = 0.999953–0.999956` (`max_abs_diff = 0.001238–0.001401`) → **reused all 24 cached entries**, resumed remaining `6` patent + `70` element queries on GPU.
- `qwen3-embedding-0.6b-hf-fp16`: `0` prior cached entries → embedded all `30` patent + `70` element queries directly on L4 GPU.

---

## 2. Ground Truth Taxonomy & Frozen Dataset Construction

Phase 3.2 maintains strict separation across ground truth types:

- **Unsur Extraction GT** (`data/evaluation/prepared/expert_references.json`): expert-defined Unsur lists per invention — used only as controlled query inputs, **never** as retrieval relevance labels.
- **Patent Retrieval GT** (`patent_level/qrels.json`): graded relevance (`0–3`) of *other* corpus patents to a complete Unsur-list query.
- **Element Retrieval GT** (`element_level/qrels.json`): graded relevance (`0–3`) of *other* distinct corpus elements (`element_id`) to a single element-name query.
- **Future Tanım Generation GT**: out of scope for Phase 3.2.

### Frozen Benchmark Manifest (`seed=20260302`)

| Artifact | Queries | Description | SHA-256 Prefix |
| --- | ---: | --- | --- |
| `patent_level/queries.json` | `25` controlled + `5` AI E2E | `all_elements` only (no title, no Tanım); `6` real cases + `19` stratified across `8` technical domains and `3` complexity buckets; separate Phase 2.6 AI-generated subset (`ai_generated_not_human_approved`) | `25f237dbac45...` |
| `element_level/queries.json` | `70` | `name_only` only (`10` per category × `7` categories); `69/70` anchored to DB elements; `10` flagged `contextually_ambiguous=True` | `2d1a808c43a9...` |
| `research_report_reference_mapping.json` | `6` reports / `42` refs | Identifier-only closed-corpus mapping (see Section 3) | `687bf0f0b97d...` |

- **Source-patent exclusion & duplicate codes:** `16` `patent_code`s have 2–3 rows in PostgreSQL with distinct `file_name`s. Exclusion filters drop **all** sibling `patent_id`s sharing `source_patent_code` (and `source_element_id` for element-level). Post-run audit confirmed **`0` self-retrieval leaks** and **`0` duplicate `element_id`s** across all 6 ranking files.
- **Real case inventory:** The 5 in-corpus evaluation patents (`P0209`, `P0257`, `P0262`, `P0400`, `P0485`) sum to exactly **`80` `all_elements` entries and `120` definitions**. `P0400` has no original BBF or research report in `data/evaluation/` (documented; controlled query uses verified PostgreSQL `all_elements`). `P0271` has full source docs in `data/evaluation/` but is **not** in the 352-patent PostgreSQL corpus (used as an out-of-corpus query with `exclude_patent_ids=[]`).
- **Unanchored element query review (`EQ047`):** `EQ047` (`"Ayar aparatı"`, `generalized_terminology`, `anchor_element_name_norm="ayar bölgesi"`) has `source_element_id=null` because the target patent uses qualified names (`"birinci ayar bölgesi"`, `"ikinci ayar bölgesi"`) rather than bare `"ayar bölgesi"`. Live inspection confirmed all 3 models retrieve exact `"ayar aparatı"` (from `P0209`) at rank #1 plus closely related adjustment elements — **valid semantic query**, retained without regenerating the frozen dataset.

---

## 3. Research Report Reference Mapping (`Araştırma Raporu`)

All 6 available `.docx` research reports (`P0209`, `P0257`, `P0262` × 2, `P0271`, `P0485`) were scanned without auto-labeling citations as relevant:

| Metric | Value |
| --- | ---: |
| Research reports scanned | `6` |
| Total extracted reference records | `42` |
| Unique external patent identifiers | `42` (`US`, `EP`, `WO`, `CN`, `DE`, `GB`, `RU`) |
| Verified in 352-patent corpus | **`0`** |
| External (out-of-corpus) | **`42`** |
| Ambiguous / unresolved | `0` / `0` |
| Closed-corpus coverage ratio | **`0.0%`** |
| Legacy `*_search_results_*.xlsx` inventoried (excluded from GT) | `10` |

Because the PostgreSQL corpus consists exclusively of internal corporate `PXXXX` records while research reports cite external prior-art publications, **out-of-corpus citations are strictly excluded from retrievable relevance counts**.

---

## 4. Candidate Pooling, Blinded Review & Relevance Grading

For every query, Top-20 candidates from each of the 3 models were merged, deduplicated (`patent_id` or `element_id`), combined with 2 deterministic out-of-pool control candidates (`seed=20260302`), shuffled, and stripped of model identity, similarity scores, and original ranks (`0` blinding leaks verified).

- **Patent-level pool:** `30` queries → **`1,435` pooled pairs** (`~47.8`/query). Provisional grade distribution: `0: 337`, `1: 831`, `2: 260`, `3: 7`.
- **Element-level pool:** `70` queries → **`2,655` pooled pairs** (`~37.9`/query). Provisional grade distribution: `0: 720`, `1: 558`, `2: 266`, `3: 1,111`.
- **Assessment criteria (0–3):** Local contextual rule/synonym/definition assessor (`ai_assisted_contextual_assessment`, **zero external LLM calls**, **never uses embedding similarity scores**). Generic-only patent matches are capped at grade `0–1`; contextually ambiguous element queries are downgraded to grade `1` when domain/definition context diverges.
- **Human adjudication files:** Excel-compatible UTF-8-SIG CSVs generated locally at `patent_level/human_review.csv` and `element_level/human_review.csv` with `0` fabricated confirmed rows.

### Evaluation Metrics & Zero-Denominator Policy

- Primary binary relevance threshold: grades **`2` and `3`** (nDCG uses graded `0–3` gains `(2^g - 1) / log2(rank + 1)`).
- `Precision@K`: conservative TREC denominator `K` (unjudged treated as non-relevant; always paired with `JudgmentCoverage@K`).
- `Recall@K`: **pooled Recall** over known relevant items in `qrels` (`None` when `0` known relevant; excluded from macro average). Exhaustive Recall@50 is intentionally omitted.
- `MRR@K` and `HitRate@K`: `None` when `0` known relevant; `nDCG@K`: `None` when `IDCG@K == 0`.

---

## 5. Actual Pure Semantic Retrieval Results (Provisional)

> All metrics below are **provisional** (`human_review_status="pending"`). **Human-confirmed** metrics are **`n/a`** for `Recall`, `MRR`, `nDCG`, and `HitRate` (`Cov@10 = 0.0000`) pending expert CSV review.

### A. Patent-Level Retrieval — Controlled Expert Queries (`all_elements`, n=25)

| Model | P@5 | R@5 | P@10 | R@10 | MRR@10 | nDCG@10 | Hit@10 | Cov@10 | P@20 | R@20 | L4 Median E2E (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EmbeddingGemma-2** | **0.3520** | **0.3053** | **0.2920** | **0.4299** | **0.7167** | **0.6993** | 0.8500 | 1.0000 | **0.2520** | **0.7036** | **0.5336** |
| Qwen3-Embedding-0.6B | 0.2400 | 0.2370 | 0.2040 | 0.3770 | 0.5110 | 0.5820 | **0.9000** | 1.0000 | 0.1800 | 0.5733 | 0.6156 |
| PatentSBERTa | 0.2560 | 0.2178 | 0.1880 | 0.2630 | 0.6167 | 0.5409 | 0.8000 | 1.0000 | 0.1560 | 0.4195 | 0.5822 |

### B. Patent-Level Retrieval — Phase 2.6 AI-Generated Queries (`all_elements`, n=5, Separate Subset)

| Model | P@5 | R@5 | P@10 | R@10 | MRR@10 | nDCG@10 | Hit@10 | P@20 | R@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EmbeddingGemma-2** | **0.3600** | **0.1279** | **0.3600** | **0.2800** | **0.6125** | **0.5999** | 1.0000 | **0.3300** | **0.5426** |
| Qwen3-Embedding-0.6B | 0.2800 | 0.0793 | 0.3000 | 0.2089 | 0.5833 | 0.4385 | 1.0000 | 0.2500 | 0.3671 |
| PatentSBERTa | 0.0400 | 0.0278 | 0.1600 | 0.1607 | 0.1690 | 0.3063 | 1.0000 | 0.2000 | 0.3467 |

*(Compared with controlled expert queries, all three models experience noticeable nDCG@10 degradation on noisier AI-extracted Unsur lists: EmbeddingGemma-2 `−0.099`, Qwen3 `−0.144`, PatentSBERTa `−0.235`.)*

### C. Patent-Level Breakdown by Research-Report Availability (nDCG@10 / Pooled R@10)

| Subset | Qwen3 | PatentSBERTa | EmbeddingGemma-2 |
| --- | ---: | ---: | ---: |
| `with_research_report_refs` | 0.5143 / 0.2005 | 0.5145 / 0.2456 | **0.6592 / 0.3257** |
| `without_research_report_refs` | 0.5990 / 0.4211 | 0.5475 / 0.2674 | **0.7094 / 0.4559** |

### D. Element-Level Retrieval — Overall (`name_only`, n=70)

| Model | P@5 | R@5 | P@10 | R@10 | MRR@10 | nDCG@10 | Hit@10 | Cov@10 | P@20 | R@20 | L4 Median E2E (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-Embedding-0.6B** | **0.7857** | 0.2414 | **0.7529** | **0.4216** | 0.8706 | **0.8107** | **0.9265** | 1.0000 | **0.7221** | **0.7370** | 0.6585 |
| PatentSBERTa | 0.7514 | **0.2483** | 0.6943 | 0.4064 | **0.8906** | 0.8007 | **0.9265** | 1.0000 | 0.6264 | 0.6494 | **0.5793** |
| EmbeddingGemma-2 | 0.7371 | 0.2257 | 0.6886 | 0.3978 | 0.8348 | 0.7555 | **0.9265** | 1.0000 | 0.6671 | 0.7073 | 0.5979 |

### E. Element-Level Breakdown by Query Category (nDCG@10 / Pooled R@10)

| Category (n=10 each) | Qwen3 | PatentSBERTa | EmbeddingGemma-2 | Category Leader (nDCG@10) |
| --- | ---: | ---: | ---: | --- |
| `exact_element_name` | **1.0000** / **0.4689** | **1.0000** / **0.4689** | 0.8101 / 0.3837 | Qwen3 / PatentSBERTa (tie) |
| `semantic_equivalent` | **0.5659** / **0.3369** | 0.4207 / 0.1091 | 0.4408 / 0.1913 | **Qwen3** |
| `technical_synonym` | 0.8664 / 0.5744 | 0.8836 / 0.5628 | **0.9228** / **0.5875** | **EmbeddingGemma-2** |
| `specific_component` | **0.8331** / 0.4451 | 0.7374 / 0.3296 | 0.7699 / **0.5172** | **Qwen3** (nDCG) / Gemma (R) |
| `generalized_terminology` | 0.7837 / 0.3507 | **0.8974** / **0.5911** | 0.7244 / 0.3428 | **PatentSBERTa** |
| `abbreviation_or_spelling_variation` | **0.7918** / **0.3755** | 0.7591 / 0.3398 | 0.7683 / 0.3748 | **Qwen3** |
| `ambiguous_technical_term` | 0.8340 / 0.3939 | **0.9069** / **0.4064** | 0.8519 / 0.3788 | **PatentSBERTa** |

### F. Ambiguous vs. Non-Ambiguous Element Queries (nDCG@10 / Pooled R@10)

| Group | Qwen3 | PatentSBERTa | EmbeddingGemma-2 |
| --- | ---: | ---: | ---: |
| `ambiguous` (n=10) | 0.8340 / 0.3939 | **0.9069 / 0.4064** | 0.8519 / 0.3788 |
| `non_ambiguous` (n=60) | **0.8068 / 0.4264** | 0.7830 / 0.4064 | 0.7394 / 0.4011 |

---

## 6. Latency & Speed-Quality Trade-Offs (NVIDIA L4 GPU)

Because `patentsberta` and part of `embeddinggemma` hit the valid CPU cache during the resumed run, a **controlled uncached probe** was executed across all three models on the same NVIDIA L4 GPU (`warmup=1` discarded).

### Single-Query Uncached Latency

| Task | Model | Embed Median (s) | Embed P95 (s) | DB Median (ms) | DB P95 (ms) | E2E Median (s) | E2E P95 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Patent (`n=10`) | `qwen3` | 0.5815 | 2.4832 | 35.8 | 213.9 | 0.6156 | 2.6888 |
| Patent (`n=10`) | `patentsberta` | 0.5414 | 5.6705 | 34.7 | 49.4 | 0.5822 | 5.7054 |
| Patent (`n=10`) | `embeddinggemma` | **0.4957** | **2.1703** | **34.1** | **46.3** | **0.5336** | **2.2087** |
| Element (`n=20`) | `qwen3` | 0.5398 | 7.9300 | 115.7 | 135.9 | 0.6585 | 8.0460 |
| Element (`n=20`) | `patentsberta` | **0.4700** | 15.4730 | **106.4** | 157.0 | **0.5793** | 15.6548 |
| Element (`n=20`) | `embeddinggemma` | 0.4867 | **0.5976** | **106.4** | **154.5** | 0.5979 | **0.8031** |

### Batched GPU Throughput (Amortized per Query)

| Model | Batch-10 Patent Total (s) | Per Patent (s) | Batch-20 Element Total (s) | Per Element (s) |
| --- | ---: | ---: | ---: | ---: |
| `qwen3` | 2.3304 | 0.2330 | 4.1133 | 0.2057 |
| `patentsberta` | **1.7367** | **0.1737** | **3.1201** | **0.1560** |
| `embeddinggemma` | 1.7921 | 0.1792 | 3.2679 | 0.1634 |

- **Speed vs. CPU:** Moving to NVIDIA L4 GPU reduced Qwen3 single-query latency from `~9–34s` (Phase 3.1 CPU) to **`0.62s` median** (**~15–55× faster**).
- **Network jitter:** High single-query P95 spikes (`8.05s`, `15.65s`) stem from Cloudflare Quick Tunnel latency variability rather than GPU compute; batched throughput stays tightly clustered at **`0.16–0.23s/query`**.
- **PostgreSQL Exact KNN cost:** `~34–36ms` median for `patent_embeddings` (352 rows) and `~106–116ms` median for deduplicated `definition_embeddings` (9,184 rows).

---

## 7. Detailed Error Analysis (Measured Findings vs. Provisional-Label Caveats)

### Patent-Level Findings
- **Generic-term & cross-domain leakage:** Even with `all_elements` lists, all three models retrieve significant numbers of cross-domain patents inside Top-10 (controlled: `embeddinggemma` `148`, `qwen3` `157`, `patentsberta` `168`) and generic-term-only low-relevance hits (`34`, `40`, `43`). **EmbeddingGemma-2** resists both failure modes best (`131` missed known relevant vs `153` for Qwen3 and `157` for PatentSBERTa).
- **Noise sensitivity on AI-generated queries:** PatentSBERTa degrades most sharply when moving from expert Unsur lists (`nDCG@10=0.5409`) to Phase 2.6 AI-extracted lists (`0.3063`), indicating weaker robustness to phrasing drift and granularity differences.

### Element-Level Findings
- **Exact-match anomaly on EmbeddingGemma-2:** On `exact_element_name`, Qwen3 and PatentSBERTa both achieve **`1.0000` nDCG@10**, whereas EmbeddingGemma-2 drops to `0.8101` due to genuine semantic drift on short single-word Turkish nouns (e.g., returning generic elements instead of exact matches on 2/10 exact queries).
- **Semantic equivalence remains the hardest category:** All three models score lowest on `semantic_equivalent` (`qwen3` `0.5659` >> `embeddinggemma` `0.4408` > `patentsberta` `0.4207`).
- **Spelling / diacritic variation:** On ASCII-folded Turkish terms (e.g., `"Saft"` for `"şaft"`), PatentSBERTa ranks the true term #1 (`0.999999`), Qwen3 recovers it at #2 after a near-orthographic distractor, while EmbeddingGemma-2 fails inside Top-5.
- **Repeated surface names across patents:** Because `name_only` deduplicates by `element_id` (not `element_name_norm`), Top-10 lists contain `446–478` repeated surface names across different patents — expected for exact lookup, though Phase 3.3 may optionally diversify by patent for Tanım drafting context.
- **Provisional-assessor caveats (measured):** Manual spot-checks confirmed the conservative Turkish stemmer occasionally marked legitimate inflected compounds as grade `0` (e.g., `"aktarım şaftı"` for `"Şaft"`, or `"termal ünite"` for `"Isı üretme birimi"`). These conservative false negatives reinforce that **final model selection requires human adjudication of `human_review.csv`**.

---

## 8. Experimental Limitations & Provisional Model Guidance

- **No conclusive winner yet:** Results are **provisional** pending human review of `1,435` patent pairs and `2,655` element pairs.
- **Current provisional signal:**
  - **Patent-level (`all_elements`):** `EmbeddingGemma-2` leads decisively on both quality (`nDCG@10=0.6993`, `R@10=0.4299`, `MRR@10=0.7167`) and L4 GPU single-query speed (`0.5336s`).
  - **Element-level (`name_only`):** `Qwen3-Embedding-0.6B` leads overall (`nDCG@10=0.8107`, `P@10=0.7529`, `R@10=0.4216`) and dominates `semantic_equivalent` (`+0.125` over #2), while `PatentSBERTa` is very close (`nDCG@10=0.8007`, highest `MRR@10=0.8906`) and excels on `ambiguous_technical_term` and `generalized_terminology`.
- **Closed-corpus limitation:** `0/42` research report citations exist in the 352-patent PostgreSQL corpus.
- **Incomplete ground truth:** Recall is pooled over Top-20 union + controls rather than exhaustive corpus judgments.
- **Transient network dependency:** Ephemeral Cloudflare Quick Tunnel introduces sporadic P95 tail latency; production deployments should use a dedicated GPU host or stable private endpoint.

---

## 9. Reproducibility & Human-Review Commands

```powershell
# 1. Verify health & stored-vector compatibility
.venv\Scripts\python.exe -m packages.rag.retrieval --health-check

# 2. (Already frozen — do not overwrite v1)
#    Build reports mapping & frozen query datasets
.venv\Scripts\python.exe -m packages.evaluation.retrieval_benchmark map-reports --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1
.venv\Scripts\python.exe -m packages.evaluation.retrieval_benchmark build-datasets --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1

# 3. Execute resumable Top-50 Exact KNN retrieval (uses cache automatically)
.venv\Scripts\python.exe -m packages.evaluation.retrieval_benchmark run-retrieval --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1 --authorized-remote --top-k 50

# 4. Build blinded candidate pools, provisional qrels & UTF-8-SIG human review CSVs
.venv\Scripts\python.exe -m packages.evaluation.retrieval_benchmark build-pools --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1

# 5. Offline evaluation (recomputes metrics, error analyses & performance report)
.venv\Scripts\python.exe -m packages.evaluation.retrieval_benchmark evaluate --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1

# 6. After human experts fill human_review.csv, import & recalculate offline (zero API/DB calls)
.venv\Scripts\python.exe -m packages.evaluation.retrieval_benchmark import-review --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1 --task patent --csv path/to/reviewed_patent.csv
.venv\Scripts\python.exe -m packages.evaluation.retrieval_benchmark import-review --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1 --task element --csv path/to/reviewed_element.csv
.venv\Scripts\python.exe -m packages.evaluation.retrieval_benchmark evaluate --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1
```

---

## 10. Recommendations for Phase 3.3 (BM25 & Hybrid Retrieval)

1. **Prioritize expert adjudication first:** Review at least the `25` controlled patent queries (especially grades `1–2` and generic-only boundaries) and the `semantic_equivalent` / `exact_element_name` / `abbreviation_or_spelling_variation` element queries so Phase 3.3 compares against **human-confirmed** qrels.
2. **Add Turkish-aware lexical retrieval (BM25) + Hybrid RRF:** Directly targets the two biggest pure-semantic failures observed in Phase 3.2 — EmbeddingGemma-2's exact-match misses and cross-domain generic-term false positives — plus Turkish morphological variants (`şaft`/`şaftı`, diacritic folding).
3. **Evaluate multi-model fusion & representation ablations:** Because `EmbeddingGemma-2` leads patent-level retrieval while `Qwen3` / `PatentSBERTa` lead element-level retrieval, test task-specific model selection and compare `title_all_elements` vs `all_elements` and `name_definition` / `full_context` representations using the **same frozen `semantic_baseline_v1` benchmark**.
4. **Extend the relevance pool when adding new retrievers:** Whenever BM25/Hybrid surfaces previously unjudged candidates, append them to the pool and recompute both Phase 3.2 and Phase 3.3 metrics against the expanded qrels.
5. **Stabilize serving infrastructure:** Keep L4/T4 GPU hosting for low latency and configure `EMBEDDING_API_KEY` authentication on a persistent endpoint before automating larger evaluations.
