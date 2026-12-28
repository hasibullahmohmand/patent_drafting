# Phase 3.3 — Turkish-Aware BM25 and Hybrid Retrieval with Reciprocal Rank Fusion

Phase 3.3 adds a zero-dependency **Turkish-aware BM25Okapi** lexical retriever (`packages/rag/search/bm25.py`) and **Reciprocal Rank Fusion (RRF)** hybrid retrieval (`packages/rag/search/fusion.py`, `packages/rag/search/hybrid.py`), evaluating **7 configurations** (`S1–S3`, `L1`, `H1–H3`) offline on the frozen Phase 3.2 benchmark using harmonized expanded judgments (`retrieval_qrels_v2`). No Google Colab calls, embedding regeneration, database writes, or Cross-Encoder reranking were performed.

> [!IMPORTANT]
> **Provisional vs. Human-Confirmed Status:** All metrics below are **PROVISIONAL** (`human_review_status="pending"`, `judgment_source="ai_assisted_contextual_assessment"`, **0 fabricated confirmed rows**). All 7 methods share the exact same expanded **`qrels_v2`** pool (`1,857` patent pairs, `2,971` element pairs). Recall values are **pooled Recall**.

---

## 1. Hybrid Retrieval Architecture

```mermaid
flowchart LR
    Q["Frozen Query\n(Patent: all_elements | Element: name_only)"]
    SEM["Phase 3.2 Exact KNN\n(pgvector <=> cosine distance)\nTop-50 (frozen rankings)"]
    BM25["Turkish-Aware BM25Okapi\n(k1=1.5, b=0.75, non-neg IDF)\nTop-50 (local in-memory index)"]
    UNION["Candidate Union & Deduplication\n(PAT_{patent_id} | ELEM_{element_id})"]
    RRF["Reciprocal Rank Fusion\nRRF(d) = Σ w_i / (k_rrf + rank_i(d))\nk_rrf=60, w_sem=1.0, w_bm25=1.0"]
    OUT["Final Top-K Ranking\nwith provenance: semantic_only | bm25_only | both"]

    Q --> SEM --> UNION
    Q --> BM25 --> UNION
    UNION --> RRF --> OUT
```

**Why RRF instead of raw score fusion?** Raw cosine similarity (`Qwen3` self-hit `0.71–0.78`, `EmbeddingGemma-2` `0.96`, `PatentSBERTa` `0.999999`) and unbounded BM25Okapi scores (`0` to `25+`) sit on incompatible, uncalibrated scales. Rank-based RRF is invariant to monotonic score scaling and requires zero fragile min-max calibration.

---

## 2. Turkish-Aware Preprocessing & BM25Okapi Formulation

### Lexical Preprocessing (`TurkishTokenizerConfig`)
Reuses `normalize_turkish()` from `packages/rag/ingestion/validators.py`:
- **Unicode NFC** + **Turkish-safe lowercasing** (`İ → i`, `I → ı`).
- **Diacritics preserved** (`ç, ğ, ı, ö, ş, ü`); no English stopwords, no aggressive stemming, no benchmark-derived synonym dictionary.
- **Compound & engineering terms:** preserves alphanumeric tokens (`a129`, `h1`, `g21`), abbreviations, English terms inside Turkish patents, and hyphenated/slashed compounds (emitting both `v-kuyruk` and sub-token `kuyruk`, `o-ring` and `ring`).
- **Template prefix stripping:** strips `Unsurlar:` / `Unsur İsmi:` so template words never distort document frequencies.

### BM25Okapi Scoring (`k1 = 1.5`, `b = 0.75`)
Uses the non-negative Lucene/Robertson Okapi IDF so ubiquitous patent terms (e.g., `gövde` in `231/352` patents) stay strictly positive while being heavily down-weighted relative to rare engineering terms:

$$\text{IDF}(t) = \ln\!\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$$

$$\text{score}(D, Q) = \sum_{t \in Q_{\text{uniq}}} \text{IDF}(t) \cdot \frac{\text{tf}(t, D) \cdot (k_1 + 1)}{\text{tf}(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

- **Zero-overlap policy:** candidates with `bm25_score <= 0.0` are deterministically omitted.
- **Tie-breaking:** `(-round(bm25_score, 12), numeric_entity_id ASC)`.
- **Independent corpora & duplicate `patent_code` policy:**
  - Patent BM25 corpus (`all_elements` only, no title/Tanım): **`352` canonical documents** (`PAT_{patent_id}`), vocab=`1,155`. All `16` duplicate `patent_code` groups (`37` rows) are distinct legitimate filings (distinct `file_name` / titles / Unsur lists) and are preserved as distinct docs; source exclusion drops **all sibling `patent_id`s** sharing `source_patent_code` before Top-K.
  - Element BM25 corpus (`name_only`, 1 doc per distinct `element_id`): **`5,796` canonical documents** (`ELEM_{element_id}`), vocab=`1,162`. Existing `9,184` definitions are attached as metadata only so repeated definitions never distort IDF/TF or occupy duplicate ranks.

---

## 3. Database Integrity & Ground Truth Audit (`retrieval_qrels_v2`)

Read-only PostgreSQL counts verified unchanged: `352` patents, `5,796` distinct `patent_elements`, `9,184` `element_definitions`, `137,760` `definition_embeddings`, `2,112` `patent_embeddings`, `6` models (`3` active), `7` representations. All Phase 3.2 `dataset_manifest.json` SHA-256 hashes verified intact.

### Grade 3 Patent Rubric & Zero-Relevant Denominator Audit
- **Patent Grade 3 labels (Phase 3.2):** `7/1,435` met the strict rubric (same domain + high non-generic coherence + context stems). Audit note: `3/7` triggered via synonym clusters with `0` exact non-generic element overlaps — flagged in `qrels_v2` for expert review to confirm Grade 3 vs Grade 2.
- **Zero-relevant queries (`grade >= 2`):** `5/25` controlled patent queries (`PQ006`, `PQ007`, `PQ009`, `PQ021`, `PQ024`), `1/5` AI-E2E query (`PQ_E2E_004`), and `2/70` element queries (`EQ015`, `EQ040`). Consequently, Recall / HitRate / MRR are averaged over `n=20/25` (patent ctrl), `n=4/5` (AI-E2E), and `n=68/70` (element), while P@K / nDCG@K include all queries (`25`, `5`, `70`).

### Fair Expanded Candidate Pools (`retrieval_qrels_v2`)

| Task | Preserved Phase 3.2 Judgments | Added (BM25/Hybrid Top-20) | Total `qrels_v2` | Grade Dist (`0 / 1 / 2 / 3`) | Confirmed / Pending |
| --- | ---: | ---: | ---: | --- | --- |
| Patent-level | `1,435` (100% preserved) | `+422` | **`1,857`** | `434 / 1,067 / 344 / 12` | `0 / 1,857` |
| Element-level | `2,655` (100% preserved) | `+316` | **`2,971`** | `720 / 799 / 295 / 1,157` | `0 / 2,971` |

Newly added candidates were assessed in **blinded mode** (retriever identity, rank, and scores stripped) using the exact same local contextual assessors from Phase 3.2.

---

## 4. Actual Benchmark Results (Harmonized `qrels_v2`, Provisional)

### A. Patent-Level — Controlled Expert Queries (`all_elements`, n=25; Rel n=20)

| Exp | Method | Hist. P3.2 nDCG@10 | P@5 | P@10 | R@10 | R@20 | MRR@10 | nDCG@10 | Hit@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | Qwen3 Semantic | 0.5820 | 0.2400 | 0.2040 | 0.3435 | 0.5045 | 0.5110 | 0.5611 | 0.9000 |
| S2 | PatentSBERTa Semantic | 0.5409 | 0.2560 | 0.1880 | 0.2267 | 0.3597 | 0.6167 | 0.5227 | 0.8000 |
| S3 | Gemma-2 Semantic | 0.6993 | 0.3520 | 0.2920 | 0.3756 | 0.6030 | 0.7167 | 0.6708 | 0.8500 |
| L1 | **BM25** | — | 0.4000 | 0.3240 | 0.4814 | 0.6506 | **0.7975** | 0.7022 | 0.9500 |
| H1 | **Qwen3 + BM25 RRF** | — | 0.3760 | 0.2960 | 0.4854 | **0.6898** | 0.7142 | 0.6657 | **1.0000** |
| H2 | PatentSBERTa + BM25 RRF | — | 0.3440 | 0.2880 | 0.3662 | 0.5871 | 0.7283 | 0.6309 | 0.9000 |
| H3 | **Gemma-2 + BM25 RRF** | — | **0.4160** | **0.3400** | **0.4932** | 0.6821 | 0.7479 | **0.7040** | 0.9500 |

**Hybrid Deltas vs. Harmonized Semantic Baselines (Patent Controlled):**
- **H1 (`Qwen3 + BM25`):** P@10 **`+9.20 pp`**, R@10 **`+14.18 pp`**, R@20 **`+18.53 pp`**, MRR@10 **`+20.32 pp`**, nDCG@10 **`+10.46 pp`** (`22` wins / `3` losses / `0` ties).
- **H2 (`PatentSBERTa + BM25`):** P@10 **`+10.00 pp`**, R@10 **`+13.95 pp`**, R@20 **`+22.74 pp`**, MRR@10 **`+11.17 pp`**, nDCG@10 **`+10.82 pp`** (`23` wins / `1` loss / `1` tie).
- **H3 (`Gemma-2 + BM25`):** P@10 **`+4.80 pp`**, R@10 **`+11.76 pp`**, R@20 **`+7.91 pp`**, MRR@10 **`+3.12 pp`**, nDCG@10 **`+3.32 pp`** (`14` wins / `7` losses / `4` ties).

### B. Patent-Level — Phase 2.6 AI-Generated Queries (`all_elements`, n=5; Rel n=4, Separate Subset)

| Exp | Method | P@5 | P@10 | R@10 | R@20 | MRR@10 | nDCG@10 | Hit@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | Qwen3 Semantic | 0.2800 | 0.3000 | 0.1664 | 0.2766 | 0.5833 | 0.4351 | 1.0000 |
| S2 | PatentSBERTa Semantic | 0.0400 | 0.1600 | 0.1354 | 0.2838 | 0.1690 | 0.3023 | 1.0000 |
| S3 | Gemma-2 Semantic | 0.3600 | **0.3600** | 0.2296 | **0.4423** | 0.6125 | 0.5956 | 1.0000 |
| L1 | BM25 | 0.3600 | 0.3000 | 0.2115 | 0.3467 | 0.5833 | 0.5409 | 1.0000 |
| H1 | **Qwen3 + BM25 RRF** | 0.4000 | 0.3200 | 0.1956 | 0.3873 | **0.8333** | 0.5646 | 1.0000 |
| H2 | PatentSBERTa + BM25 RRF | 0.3600 | 0.3000 | 0.2234 | 0.3914 | 0.6667 | 0.4867 | 1.0000 |
| H3 | **Gemma-2 + BM25 RRF** | **0.4400** | **0.3600** | **0.2468** | 0.4304 | 0.7083 | **0.6242** | 1.0000 |

### C. Element-Level — All Categories (`name_only`, n=70; Rel n=68)

| Exp | Method | Hist. P3.2 nDCG@10 | P@5 | P@10 | R@10 | R@20 | MRR@10 | nDCG@10 | Hit@10 | Cov@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | Qwen3 Semantic | 0.8107 | 0.7857 | **0.7529** | **0.4126** | 0.7190 | 0.8706 | 0.8106 | 0.9265 | 1.0000 |
| S2 | PatentSBERTa Semantic | 0.8007 | 0.7514 | 0.6943 | 0.3991 | 0.6359 | 0.8906 | 0.8006 | 0.9265 | 1.0000 |
| S3 | Gemma-2 Semantic | 0.7555 | 0.7371 | 0.6886 | 0.3887 | 0.6910 | 0.8348 | 0.7552 | 0.9265 | 1.0000 |
| L1 | BM25 | — | 0.7314 | 0.6729 | 0.3796 | 0.5989 | 0.8507 | 0.7686 | 0.8824 | 0.9286 |
| H1 | **Qwen3 + BM25 RRF** | — | **0.7971** | **0.7529** | 0.4060 | 0.7011 | 0.8902 | **0.8354** | 0.9265 | 1.0000 |
| H2 | **PatentSBERTa + BM25 RRF** | — | 0.7686 | 0.6986 | 0.4031 | 0.6487 | **0.9259** | 0.8156 | **0.9559** | 1.0000 |
| H3 | **Gemma-2 + BM25 RRF** | — | 0.7886 | 0.7257 | 0.4118 | **0.7215** | 0.9147 | 0.8196 | 0.9412 | 1.0000 |

**Hybrid Deltas vs. Harmonized Semantic Baselines (Element-Level):**
- **H1 (`Qwen3 + BM25`):** P@10 `0.00 pp`, R@10 `−0.66 pp`, R@20 `−1.78 pp`, MRR@10 **`+1.96 pp`**, nDCG@10 **`+2.48 pp`** (`19` wins / `12` losses / `39` ties).
- **H2 (`PatentSBERTa + BM25`):** P@10 `+0.43 pp`, R@10 `+0.40 pp`, R@20 `+1.28 pp`, MRR@10 **`+3.53 pp`**, nDCG@10 **`+1.51 pp`** (`14` wins / `6` losses / `50` ties).
- **H3 (`Gemma-2 + BM25`):** P@10 **`+3.71 pp`**, R@10 **`+2.31 pp`**, R@20 **`+3.05 pp`**, MRR@10 **`+7.99 pp`**, nDCG@10 **`+6.44 pp`** (`23` wins / `11` losses / `36` ties).

### D. Element-Level nDCG@10 by Query Category (All 7 Methods, `qrels_v2`)

| Category (n=10) | S1 Qwen3 | S2 SBERTa | S3 Gemma | L1 BM25 | H1 Qwen+B | H2 SB+B | H3 Gem+B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_element_name` | **1.0000** | **1.0000** | 0.8101 | **1.0000** | **1.0000** | **1.0000** | 0.9227 |
| `semantic_equivalent` | **0.5653** | 0.4196 | 0.4388 | 0.5253 | 0.4979 | 0.4468 | 0.4981 |
| `technical_synonym` | 0.8664 | 0.8836 | 0.9228 | 0.8759 | 0.9020 | 0.8958 | **0.9230** |
| `specific_component` | 0.8331 | 0.7374 | 0.7699 | 0.8424 | **0.9077** | 0.7988 | 0.8418 |
| `generalized_terminology` | 0.7837 | **0.8974** | 0.7244 | 0.8711 | 0.8294 | 0.8867 | 0.8444 |
| `abbreviation_or_spelling_variation` | 0.7918 | 0.7591 | 0.7683 | 0.3643 | **0.8197** | 0.7828 | 0.8104 |
| `ambiguous_technical_term` | 0.8340 | **0.9069** | 0.8519 | 0.9009 | 0.8910 | 0.8986 | 0.8966 |

*(Secondary sensitivity at threshold Grade ≥ 1 preserves the exact same qualitative ranking: hybrid configurations match or beat their semantic baselines across both tasks.)*

---

## 5. Candidate Overlap & Why Hybrid Works (and Where It Regresses)

| Task / Model (Top-10) | Avg Inter | Mean Jaccard | Sem-Only Rel | BM25-Only Rel | Shared Rel |
| --- | ---: | ---: | ---: | ---: | ---: |
| Patent — `qwen3` vs BM25 | `2.96` | **`0.1823`** | `27` | **`57`** | `24` |
| Patent — `patentsberta` vs BM25 | `1.96` | **`0.1145`** | `29` | **`63`** | `18` |
| Patent — `embeddinggemma` vs BM25 | `3.96` | **`0.2571`** | `35` | **`43`** | `38` |
| Element — `qwen3` vs BM25 | `5.23` | `0.4517` | `193` | `137` | `334` |
| Element — `patentsberta` vs BM25 | `5.16` | `0.4573` | `143` | `128` | `343` |
| Element — `embeddinggemma` vs BM25 | `5.27` | `0.4698` | `144` | `133` | `338` |

- **High complementarity on patent-level retrieval:** Semantic and BM25 Top-10 lists share only `2–4` patents out of `10`, and BM25 finds **`43–63` relevant patents missed by semantic search**, driving `+3.3` to `+10.8 pp` nDCG@10 gains across all three models.
- **Targeted rescue on element-level retrieval:** BM25 rescues EmbeddingGemma-2's exact-match misses (`exact_element_name` `0.8101 → 0.9227`), lifting `EQ008` (`+0.5716`) and `EQ010` (`+0.5549`), and lifts `specific_component` for Qwen3 (`0.8331 → 0.9077`).
- **Honest regressions:**
  - On **`abbreviation_or_spelling_variation`**, pure BM25 collapses (`0.3643` nDCG@10) because diacritics are preserved (`Saft` ≠ `şaft`, `Sensor` ≠ `sensör`). Yet **all three Hybrids beat their semantic baselines** (`+2.4` to `+4.2 pp`) because semantic search covers ASCII variants while BM25 strengthens valid exact tokens!
  - On **`semantic_equivalent`**, equal-weight BM25 pulls **Qwen3 down** (`0.5653 → 0.4979`, e.g., `EQ020` `−0.8571`, `EQ016` `−0.5012`) because BM25 over-rewards generic head nouns (`birimi`, `elemanı`). Phase 3.4 Cross-Encoder reranking or query-adaptive weighting directly addresses this.

---

## 6. Latency & Estimated Production Model

### Measured Offline Pure-Python Execution (Separate from Live L4 GPU)
- PostgreSQL corpus load (read-only): `223.1 ms`
- Index build: Patent (`352` docs) `21.93 ms`; Element (`5,796` docs) `36.87 ms`
- **Median / P95 query latency:** Patent BM25 **`0.857 ms / 1.110 ms`**, Element BM25 **`0.215 ms / 0.601 ms`**, RRF fusion (50+50) **`0.560–0.709 ms / 0.996–1.009 ms`**.

### Clearly Labeled Estimated Production Latency (Live L4 Semantic + Local BM25 + RRF)
*(Estimates only, combining Phase 3.2 live L4 GPU medians `0.534–0.659s` with Phase 3.3 offline BM25/RRF medians `< 2 ms`)*:
- **Sequential:** `semantic_med + 1.5 ms` → Patent `~0.535–0.617s`, Element `~0.580–0.660s`.
- **Parallel (semantic ‖ BM25) + RRF:** `max(semantic_med, 0.9 ms) + 0.7 ms` → essentially identical to semantic-only latency (`< 0.3%` overhead).

---

## 7. Exploratory RRF Sensitivity (Separate from Primary Baseline)

Exploratory grid (`k_rrf ∈ {20, 40, 60, 100}`, `depth ∈ {20, 50}`) showed very stable performance — **not** used to tune the fixed primary `k_rrf=60, depth=50` baseline:
- **H3 (`Gemma-2 + BM25`, patent controlled, `depth=50`):** `k_rrf=20` → `0.7069`, `40` → `0.7016`, `60` → `0.7040`, `100` → `0.7030`.
- **H1 (`Qwen3 + BM25`, element, `depth=50`):** `k_rrf=20` → `0.8391`, `40` → `0.8352`, `60` → `0.8354`, `100` → `0.8348`.

---

## 8. Limitations, Recommendations & Future Work

- **Provisional qrels:** All metrics remain provisional until domain experts adjudicate the updated `human_review.csv` files (`1,857` patent / `2,971` element pairs, preserving `0` fabricated confirmed grades).
- **Strongest provisional configurations:**
  - **Patent-level (`all_elements`):** **`H3` (`EmbeddingGemma-2 + BM25 RRF`)** — best P@5 (`0.4160`), P@10 (`0.3400`), R@10 (`0.4932`), nDCG@10 (`0.7040`), and AI-E2E nDCG@10 (`0.6242`). Note `L1` (Pure BM25) is remarkably competitive (`MRR@10=0.7975`, `nDCG@10=0.7022`) at `< 1 ms`.
  - **Element-level (`name_only`):** **`H1` (`Qwen3 + BM25 RRF`)** — best P@5 (`0.7971`), P@10 (`0.7529`), nDCG@10 (`0.8354`); **`H2` (`PatentSBERTa + BM25 RRF`)** leads `MRR@10` (`0.9259`) and `Hit@10` (`0.9559`).
- **Representation ablations (future separate experiment):** Test `title_all_elements` vs `all_elements` and `name_definition` / `name_definition_title` / `full_context` without mixing them into Phase 3.3.
- **Recommendations for Phase 3.4 (Cross-Encoder Reranking):**
  1. Rerank the **Top-50 Hybrid RRF candidate pool** (especially `H3` for patent-level and `H1` for element-level) using a multilingual Cross-Encoder (e.g., `bge-reranker-v2-m3` or Qwen3-Reranker).
  2. Target the two clear hybrid failure modes: (a) suppressing generic head-noun matches from BM25 on `semantic_equivalent` queries, and (b) resolving cross-domain patent false positives using title/definition context.
  3. Complete human review of `qrels_v2` (prioritizing the `422` new patent pairs, `316` new element pairs, and the `3` synonym-driven Grade 3 patent pairs).

---

## 9. Reproducible Execution Command

```powershell
.venv\Scripts\python.exe -m packages.evaluation.hybrid_benchmark run-all `
  --phase32-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1 `
  --output-dir evaluations/retrieval/phase_3_3/hybrid_baseline_v1
```
