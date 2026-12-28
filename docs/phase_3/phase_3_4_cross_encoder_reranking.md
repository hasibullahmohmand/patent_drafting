# Phase 3.4 — Cross-Encoder Reranking with BAAI/bge-reranker-v2-m3

Phase 3.4 integrates and rigorously benchmarks the multilingual Cross-Encoder reranker **`BAAI/bge-reranker-v2-m3`** on top of the frozen ARIES Phase 3.2 (pure semantic) and Phase 3.3 (Turkish-aware BM25Okapi + Reciprocal Rank Fusion) retrieval pipelines, keeping representations strictly fixed (`all_elements` for patent-level, `name_only` for element-level) to isolate the causal effect of Cross-Encoder reranking alone.

> [!IMPORTANT]
> **Provisional Ground Truth Status:** All relevance metrics below are **PROVISIONAL** (`retrieval_qrels_v3`, `human_review_status="pending"`, **`0` human-confirmed rows**). Human-confirmed metrics remain unavailable pending domain expert review of the blinded CSV sheets. All Recall metrics are **pooled Recall** over the judged candidate pool, not exhaustive corpus Recall.

---

## 1. Research Objective

Determine empirically whether adding a multilingual Cross-Encoder second-stage reranker (`BAAI/bge-reranker-v2-m3`) improves patent-level and element-level ranking quality over pure semantic, BM25, and Hybrid RRF baselines — and whether any measured gains justify the added computational latency and operational complexity.

---

## 2. Research Questions

1. Does Cross-Encoder reranking improve patent-level `all_elements` retrieval over BM25 and Hybrid RRF?
2. Does Cross-Encoder reranking improve element-level `name_only` retrieval over pure semantic and Hybrid RRF?
3. Which upstream candidate generator benefits most from Cross-Encoder reranking?
4. Do gains concentrate in specific Turkish technical query categories (e.g., abbreviations, semantic equivalents, synonyms, ambiguous terms, specific components)?
5. Does reranking fewer candidates (Top-10 / Top-20 / Top-30 prefix) match or outperform full Top-50 reranking at lower inference cost?
6. Are observed differences statistically distinguishable from noise under query-level paired bootstrap resampling?

---

## 3. Hypotheses

- **H1 (Patent-Level):** Joint query-candidate attention over full `all_elements` lists will modestly improve `nDCG@10` on weaker upstream generators (`hybrid_qwen3`) and potentially reduce generic term noise introduced by BM25.
- **H2 (Element-Level):** On short `name_only` Turkish technical terms, Cross-Encoder reranking will yield its clearest gains on `abbreviation_or_spelling_variation` and `semantic_equivalent` queries while keeping `exact_element_name` near ceiling.
- **H3 (Depth Sensitivity):** Reranking the full Top-50 pool may over-promote lexically distant distractors lacking surrounding definition context; prefix reranking (`Top-20`/`Top-30`) may offer a superior quality-latency trade-off.

---

## 4. Bi-Encoder vs. Cross-Encoder Architecture

| Dimension | Bi-Encoder (Phase 3.1–3.3) | Cross-Encoder (Phase 3.4) |
| --- | --- | --- |
| Encoding | Query and candidate encoded **independently** into dense vectors | Query and candidate encoded **jointly** (`<s> query </s></s> candidate </s>`) |
| Token interaction | Cosine similarity at vector level only | Full multi-layer bidirectional cross-attention across all token pairs |
| Offline indexing | Precomputable & stored in PostgreSQL `pgvector` (`139,872` vectors) | **Cannot** be precomputed or stored in vector tables; scored at query time |
| Latency scaling | `O(1)` embedding + sub-second KNN scan | `O(K)` forward passes per query (amortized via batching) |
| Best role | First-stage candidate generation (high recall) | Second-stage precision reranking over a small candidate pool (`K=10..50`) |

---

## 5. BGE Model Selection Rationale

`BAAI/bge-reranker-v2-m3` (reported model specification, distinct from experimentally measured results):

- **Architecture:** XLM-RoBERTa-Large Cross-Encoder (`bge-m3` backbone, ~568M parameters, `AutoModelForSequenceClassification`).
- **Multilingual coverage:** 100+ languages, explicitly suited for mixed Turkish–English engineering patent terminology.
- **Sequence length:** Architectural maximum `8,192` tokens; fine-tuned recommended `max_length=1024`.
- **Precision:** Native `fp16` GPU inference recommended.
- **Licensing & deployment:** Standalone FastAPI service on port `8001` avoids downloading weights locally and avoids touching existing embedding vectors.

---

## 6. Joint Query-Candidate Tokenization

Every pair is tokenized as `[<s>] + query_tokens + [</s>, </s>] + candidate_tokens + [</s>]` with `padding=True`, `truncation=True`, `max_length=1024`. Because both sides attend jointly to one another, Turkish compound nouns, abbreviations, and morphological variants interact token-by-token inside every transformer layer.

---

## 7. Relevance Logits vs. Optional Sigmoid Normalization

The model outputs unbounded **raw relevance logits** (`normalize=false` by default). Raw logits preserve strict monotonic ordering for ranking and tie-breaking without saturating extreme pairs into `[0, 1]`. Optional sigmoid normalization (`σ(z)`) is supported by the provider contract for interpretability experiments, **but raw logits must never be interpreted as calibrated relevance probabilities**.

---

## 8. Remote GPU Service Architecture

```mermaid
flowchart LR
    subgraph Local["Local ARIES Workspace (Windows)"]
        Runner["reranker_benchmark.py\n& CrossEncoderRerankingService"]
        Cache[("Atomic Score Cache\n(SHA-256 content-hashed JSON)")]
        PG[("PostgreSQL + pgvector\n(352 patents, 139,872 vectors)\nREAD-ONLY")]
        Runner <--> Cache
        Runner --> PG
    end

    subgraph Tunnels["Ephemeral HTTPS Quick Tunnels"]
        CF8000["HTTPS Tunnel (Port 8000)"]
        CF8001["HTTPS Tunnel (Port 8001)"]
    end

    subgraph Colab["Google Colab (NVIDIA L4 GPU, 23 GB)"]
        Emb["Embedding Server :8000\nQwen3 + PatentSBERTa + Gemma-2"]
        Rr["Standalone Reranker Server :8001\nBAAI/bge-reranker-v2-m3 (FP16)"]
    end

    Runner -- "GET /health (emb verification)" --> CF8000 --> Emb
    Runner -- "POST /rerank (batch_size=16)" --> CF8001 --> Rr
```

---

## 9. Colab Endpoint Lifecycle & Operational Resilience

- Both remote services run in separate processes on the same Google Colab NVIDIA L4 GPU (`:8000` embeddings, `:8001` reranker) behind temporary Cloudflare Quick Tunnels configured exclusively via gitignored `.env` variables.
- **No active temporary Cloudflare URLs or API keys** are recorded in tracked documentation.
- During Stage 2 execution, two Cloudflare Quick Tunnel drops occurred (a `WinError 10060` timeout after `1,299` saved pairs, and an `HTTP 530` / Cloudflare Error `1033` after `4,481` saved pairs). Each interruption preserved the exact atomic cache and resumed cleanly with zero lost work.
- During the `colab_reranker_server.py` audit, moving `DocItem`/`RerankRequest` to module scope (removing `from __future__ import annotations`) fixed FastAPI body/OpenAPI schema resolution.

---

## 10. Checkpoint Recovery & Interrupted Execution

```mermaid
flowchart TD
    Start["run-rerank invoked\n(authorized scope, batch_size=16)"] --> Load["Load frozen Top-50 pairs\n+ existing atomic JSON cache"]
    Load --> Check{"Cache key hit\nOR intra-query dup?"}
    Check -- Yes --> Reuse["Reuse cached score/telemetry\n(0 remote HTTP calls)"]
    Check -- No --> Call["POST /rerank\n(bounded retries + timeout)"]
    Call -- OK --> Save["Atomic write (.json.tmp -> .json)\nper query"]
    Call -- "Timeout / HTTP 530" --> Abort["Persist cache + write\nrun_metadata.json status='interrupted'\n(NO fallback scores)"]
    Reuse --> Next["Deterministic sort & next query"]
    Save --> Next
    Next --> Done["Finalize reranked_rankings.json\n& reranker_scores.json"]
```

- **Run 1:** Scored `1,299` patent-level pairs (`1,298.5s`, `13` retries), interrupted cleanly on `RerankerTimeoutError`.
- **Run 2:** Reused all `1,299` pairs in `0.2s`, completed `patent_level` (`2,235/2,235` saved to disk) and advanced `element_level` to `2,246/4,900` (`4,049.0s`, `16` retries), interrupted cleanly on Cloudflare `HTTP 530` (`Error 1033`).
- **5-Pair Cache Compatibility Spot Check (prior to Run 3):** Passed with `compatible=true`, **`max_abs_diff=0.003906`** (12.8× tighter than `0.05` FP16 tolerance), exact matching `token_length` (`143, 144, 53, 199, 101`) and `precision="fp16"`.
- **Run 3 (final):** Added intra-query `ckey` deduplication; reused `14,021` pairs across configs, scored the final `979` distinct uncached entries in `139` API calls (**`147.684s`**, **`0` errors**, **`0` retries**), completing `7,135 / 7,135` unique `(query_id, candidate_id)` pairs!

---

## 11. Experimental Design

```mermaid
flowchart LR
    Q["Frozen Queries\n(25 ctrl + 5 AI patent;\n70 element)"] --> P32["Phase 3.2/3.3 Top-50\n(BM25, Qwen3, H1, H3)"]
    P32 --> Pairs["Canonical Pairs ONLY\n(all_elements / name_only;\nNO grades, NO ranks)"]
    Pairs --> BGE["BAAI/bge-reranker-v2-m3\n(FP16, max_len=1024, raw logits)"]
    BGE --> Sort["Deterministic Sort\n(score DESC, orig_rank ASC, id ASC)"]
    Sort --> Qrels["Expand qrels_v2 -> qrels_v3\n(blinded provisional rubric)"]
    Qrels --> Eval["Fair Harmonized Eval\n(identical qrels_v3 for all pairs;\nBootstrap 95% CI + Depth Top-10/20/30/50)"]
```

- **Patent-level paired configs (controlled `n=25`, separate AI-generated `n=5`):**
  - `P1` vs `P2`: `bm25` vs `bm25 + BGE-M3`
  - `P3` vs `P4`: `hybrid_qwen3` vs `hybrid_qwen3 + BGE-M3`
  - `P5` vs `P6` (primary): `hybrid_embeddinggemma` vs `hybrid_embeddinggemma + BGE-M3`
- **Element-level paired configs (`n=70`, 7 categories × 10):**
  - `E1` vs `E2`: `qwen3` vs `qwen3 + BGE-M3`
  - `E3` vs `E4` (primary): `hybrid_qwen3` vs `hybrid_qwen3 + BGE-M3`
  - `E5` vs `E6`: `hybrid_embeddinggemma` vs `hybrid_embeddinggemma + BGE-M3`

---

## 12. Frozen Benchmark Datasets

Verified unchanged via SHA-256 against `evaluations/retrieval/phase_3_2/semantic_baseline_v1/dataset_manifest.json`:

- `patent_level/queries.json`: `25` controlled expert queries + `5` Phase 2.6 AI-generated queries (`all_elements` only; no title, no Tanım).
- `element_level/queries.json`: `70` queries (`name_only`, 7 categories × 10).
- Source-patent exclusion and sibling `patent_code` deduplication preserved verbatim.

---

## 13. Candidate-Set Construction & Zero-Leakage Guarantee

- Each query-candidate pair contains **only** raw canonical text (`query_text`, `candidate_text`). No relevance grades, human annotations, original ranks, retrieval scores, or method names ever enter the Cross-Encoder input.
- Automated `integrity_report.json` verified **`all_checks_passed: true`**:
  - `patent_level`: `candidate_membership_identical=true`, `recall_at_50_invariant=true`, `0` mismatches.
  - `element_level`: `candidate_membership_identical=true`, `recall_at_50_invariant=true`, `0` mismatches.

---

## 14. Workload Deduplication

| Task | Requested Pairs | Unique `(q, c)` Pairs | Cross-Config Reuse |
| --- | ---: | ---: | ---: |
| Patent-level (`bm25`, `hybrid_qwen3`, `hybrid_embeddinggemma`) | `4,500` | `2,235` | `2,265` (`50.3%`) |
| Element-level (`qwen3`, `hybrid_qwen3`, `hybrid_embeddinggemma`) | `10,500` | `4,900` | `5,600` (`53.3%`) |
| **Combined** | **`15,000`** | **`7,135`** | **`7,865` (`52.4%`)** |

Because multiple distinct `element_id` records share identical Turkish `name_only` text strings, content-hashed caching + intra-query deduplication compressed the entire `15,000`-pair benchmark into just **`4,105` distinct model inferences** — a **`72.6%` total reduction** in inference calls.

---

## 15. Score Cache Design & Unknown-Revision Caveat

Cache keys (`SHA-256`) hash: `reranker_model_id`, `model_revision`, `numerical_precision`, `inference_configuration`, `max_sequence_length`, `score_normalization`, `query_text_hash`, and `candidate_text_hash` — intentionally **excluding** the endpoint URL so Cloudflare tunnel restarts do not invalidate compatible entries.

> [!WARNING]
> **Unknown Model Revision Caveat:** The running Colab reranker server returned `model_revision: null`. Cache compatibility across the tunnel restart was explicitly verified via a 5-pair live spot check (`max_abs_diff = 0.003906`, matching `fp16` precision and exact token lengths) rather than assumed from the model name alone. Future model-instance changes with `model_revision: null` must repeat this verification before reusing cached entries.

---

## 16. Ground Truth Expansion (`retrieval_qrels_v2 → retrieval_qrels_v3`)

Expanding reranked Top-20 pools (including offline depth-prefix Top-20 pools) exposed previously unjudged candidates promoted from ranks 21–50. All Phase 3.3 `qrels_v2` judgments were preserved verbatim; newly promoted pairs were enriched from read-only PostgreSQL metadata and adjudicated provisionally via the blinded Phase 3.2/3.3 rubric (never using BGE scores):

| Task | Preserved (`qrels_v2`) | Newly Added | Total (`qrels_v3`) | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Confirmed | Pending |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Patent-level | `1,857` | `+163` | **`2,020`** | `482` | `1,161` | `365` | `12` | `0` | `2,020` |
| Element-level | `2,971` | `+384` | **`3,355`** | `898` | `888` | `329` | `1,240` | `0` | `3,355` |
| **Combined** | **`4,828`** | **`+547`** | **`5,375`** | **`1,380`** | **`2,049`** | **`694`** | **`1,252`** | **`0`** | **`5,375`** |

---

## 17. Fair Metric Comparison Methodology

- Every baseline and reranked ranking is scored on the **exact same `retrieval_qrels_v3`** file (`Cov@10 = 1.0000` across all configs).
- Primary binary relevance threshold: grades `2` and `3`. Graded gains for nDCG: `(2^g - 1) / log2(rank + 1)`.
- Zero-denominator queries (`0` known relevant items) return `None` for Recall/MRR/HitRate/nDCG and are excluded from macro averages (reported explicitly via `n(Rel)`).
- Uncertainty estimated via seeded query-level paired bootstrap (`seed=42`, `n_bootstrap=2000`, resampling queries — never candidate pairs).

---

## 18. All Experimental Results (Provisional, Harmonized `retrieval_qrels_v3`)

### A. Historical Phase 3.3 (`qrels_v2`) vs. Harmonized Phase 3.4 Baselines (`qrels_v3`)

| Task | Config | P3.3 `qrels_v2` nDCG@10 | Harmonized `qrels_v3` nDCG@10 | Δ Pool Shift |
| --- | --- | ---: | ---: | ---: |
| Patent controlled (`n=25`) | `bm25` | `0.7022` | `0.7008` | `-0.0014` |
| Patent controlled (`n=25`) | `hybrid_qwen3` | `0.6657` | `0.6646` | `-0.0011` |
| Patent controlled (`n=25`) | `hybrid_embeddinggemma` | `0.7040` | `0.7023` | `-0.0017` |
| Element (`n=70`) | `qwen3` | `0.8106` | `0.8032` | `-0.0074` |
| Element (`n=70`) | `hybrid_qwen3` | `0.8354` | `0.8281` | `-0.0073` |
| Element (`n=70`) | `hybrid_embeddinggemma` | `0.8196` | `0.8130` | `-0.0066` |

*(Pool expansion slightly lowered baseline nDCG@10 because newly discovered Grade 1–3 candidates raised IDCG@10, confirming why re-evaluating baselines on `qrels_v3` is essential.)*

### B. Patent-Level — Controlled Expert Queries (`all_elements`, n=25, n(Rel)=20)

| ID | Method | P@5 | P@10 | P@20 | R@5 | R@10 | R@20 | MRR@10 | nDCG@5 | nDCG@10 | nDCG@20 | Hit@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | `bm25` | `0.4000` | `0.3240` | `0.2560` | `0.3983` | `0.4731` | `0.6380` | **`0.7975`** | `0.7010` | `0.7008` | `0.7100` | `0.9500` |
| P2 | `bm25 + BGE-M3` | `0.4000` | `0.3360` | `0.2760` | `0.3253` | `0.4241` | `0.6254` | `0.6931` | `0.6826` | `0.6804` | `0.7007` | `0.9000` |
| P3 | `hybrid_qwen3` | `0.3760` | `0.2960` | `0.2720` | `0.3936` | `0.4784` | **`0.6740`** | `0.7142` | `0.6664` | `0.6646` | `0.7022` | **`1.0000`** |
| P4 | `hybrid_qwen3 + BGE-M3` | `0.4000` | `0.3280` | `0.2740` | `0.3337` | `0.4334` | `0.6487` | `0.6922` | `0.6845` | `0.6860` | `0.7086` | `0.9000` |
| P5 | `hybrid_embeddinggemma` | **`0.4160`** | **`0.3400`** | `0.2760` | `0.3540` | **`0.4847`** | `0.6686` | `0.7479` | **`0.7010`** | **`0.7023`** | **`0.7238`** | `0.9500` |
| P6 | `hybrid_embeddinggemma + BGE-M3` | `0.4080` | `0.3320` | **`0.2860`** | `0.3353` | `0.4287` | `0.6443` | `0.7172` | `0.6889` | `0.6751` | `0.7031` | `0.9000` |

### C. Patent-Level — Phase 2.6 AI-Generated Queries (`all_elements`, n=5, n(Rel)=4, Separate, Not Human-Approved)

| Method | P@5 | P@10 | R@10 | R@20 | MRR@10 | nDCG@10 | nDCG@20 | Hit@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | `0.3600` | `0.3000` | `0.2061` | `0.3341` | `0.5833` | `0.5409` | `0.5679` | `1.0000` |
| `bm25 + BGE-M3` | `0.3600` | `0.3600` | `0.2518` | `0.3765` | `0.7500` | `0.5564` | `0.5539` | `1.0000` |
| `hybrid_qwen3` | `0.4000` | `0.3200` | `0.1862` | `0.3738` | `0.8333` | `0.5646` | `0.5754` | `1.0000` |
| `hybrid_qwen3 + BGE-M3` | `0.4000` | `0.3400` | `0.2405` | `0.3343` | **`0.8750`** | `0.5783` | `0.5698` | `1.0000` |
| `hybrid_embeddinggemma` | **`0.4400`** | `0.3600` | `0.2418` | **`0.4150`** | `0.7083` | **`0.6242`** | **`0.6261`** | `1.0000` |
| `hybrid_embeddinggemma + BGE-M3` | **`0.4400`** | **`0.4000`** | **`0.2688`** | `0.3899` | **`0.8750`** | `0.5680` | `0.5596` | `1.0000` |

### D. Element-Level — All Frozen Queries (`name_only`, n=70, n(Rel)=68)

| ID | Method | P@5 | P@10 | P@20 | R@5 | R@10 | R@20 | MRR@10 | nDCG@5 | nDCG@10 | nDCG@20 | Hit@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | `qwen3` | `0.7857` | `0.7529` | `0.7221` | `0.2200` | `0.3902` | `0.6809` | `0.8706` | `0.8136` | `0.8032` | `0.8083` | `0.9265` |
| E2 | `qwen3 + BGE-M3` | `0.8029` | `0.7643` | `0.7314` | `0.2176` | `0.3893` | `0.6842` | `0.8922` | `0.8358` | `0.8164` | `0.8227` | `0.9118` |
| E3 | `hybrid_qwen3` | `0.7971` | `0.7529` | `0.7071` | `0.2180` | `0.3838` | `0.6720` | `0.8902` | `0.8477` | `0.8281` | `0.8259` | `0.9265` |
| E4 | `hybrid_qwen3 + BGE-M3` | **`0.8057`** | **`0.7700`** | `0.7229` | `0.2323` | **`0.4052`** | `0.6886` | `0.8951` | `0.8444` | **`0.8306`** | `0.8325` | `0.9265` |
| E5 | `hybrid_embeddinggemma` | `0.7886` | `0.7257` | `0.6907` | **`0.2438`** | `0.3887` | `0.6810` | **`0.9147`** | **`0.8486`** | `0.8130` | `0.8181` | **`0.9412`** |
| E6 | `hybrid_embeddinggemma + BGE-M3` | `0.8000` | `0.7657` | **`0.7393`** | `0.2151` | `0.3981` | **`0.7020`** | `0.8793` | `0.8455` | `0.8266` | **`0.8374`** | `0.9265` |

---

## 19. Sanitized Improvement Examples

- **Patent-level (`hybrid_embeddinggemma`):** `PQ009` (`+0.2020`), `PQ002` (`+0.1637`, first relevant rank `2 → 1`), `PQ001` (`+0.1137`, `2 → 1`), `PQ004` (`+0.1116`, `4 → 3`).
- **Element-level (`hybrid_qwen3`):** `EQ014` (`semantic_equivalent`, `+0.4682`), `EQ056` (`abbreviation_or_spelling_variation`, `+0.4363`), `EQ016` (`semantic_equivalent`, `+0.3868`, first relevant rank `5 → 2`), `EQ012` (`semantic_equivalent`, `+0.2455`), `EQ059` (`abbreviation_or_spelling_variation`, `+0.2201`, `2 → 1`).

---

## 20. Sanitized Regression Examples

- **Patent-level (`hybrid_embeddinggemma`):** `PQ024` (`-0.2318`), `PQ025` (`-0.1569`, first relevant rank `3 → 18`), `PQ021` (`-0.1428`), `PQ023` (`-0.1392`), `PQ008` (`-0.1386`).
- **Element-level (`hybrid_qwen3`):** `EQ040` (`specific_component`, `-1.0000`), `EQ048` (`generalized_terminology`, `-0.3237`), `EQ018` (`semantic_equivalent`, `-0.3164`), `EQ017` (`semantic_equivalent`, `-0.1536`, first relevant rank `3 → 14`).

*(Note: On `hybrid_embeddinggemma` element-level, Top-50 reranking removed `138` non-relevant items from Top-10 and promoted `108` relevant items into Top-10 vs `80` demoted.)*

---

## 21. Category-Level Analysis (Primary Element: `hybrid_qwen3` vs `+ BGE-M3`)

| Category | n | Base nDCG@10 | Reranked nDCG@10 | Δ nDCG@10 | Base MRR@10 | Reranked MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abbreviation_or_spelling_variation` | `10` | `0.8197` | **`0.8892`** | **`+0.0695`** | `0.9500` | **`1.0000`** |
| `semantic_equivalent` | `10` | `0.4826` | **`0.5304`** | **`+0.0478`** | `0.5593` | `0.5185` |
| `ambiguous_technical_term` | `10` | `0.8910` | **`0.9104`** | **`+0.0194`** | `1.0000` | `1.0000` |
| `exact_element_name` | `10` | `1.0000` | `1.0000` | `+0.0000` | `1.0000` | `1.0000` |
| `technical_synonym` | `10` | `0.8665` | `0.8663` | `-0.0002` | `1.0000` | `1.0000` |
| `generalized_terminology` | `10` | `0.8294` | `0.8224` | `-0.0069` | `0.8000` | **`0.8200`** |
| `specific_component` | `10` | **`0.9077`** | `0.7951` | **`-0.1126`** | `0.8889` | `0.8889` |

Cross-Encoder attention noticeably helps spelling/abbreviation variants and semantic equivalents, leaves exact matches perfect (`1.0000`), and struggles most on `specific_component` (where lacking Tanım context causes fine-grained component distinctions to drift).

---

## 22. Truncation Analysis (`max_length = 1024`)

| Task | Unique Pairs | Truncated | Trunc Rate | Pair Med / P95 / Max Tokens | Min Tokens | Query / Cand Separate Counts |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `patent_level` (`all_elements`) | `2,235` | **`0`** | **`0.0%`** | `134.0 / 241.3 / 489` | `38` | `n/a` (not exposed by server) |
| `element_level` (`name_only`) | `4,900` | **`0`** | **`0.0%`** | `10.0 / 15.0 / 23` | `6` | `n/a` (not exposed by server) |

**Zero truncation occurred** across all `7,135` unique pairs; even the longest patent-level `all_elements` pair (`489` tokens) fit comfortably below half of the `1024`-token budget.

---

## 23. Reranking-Depth Sensitivity (Offline Prefix Reuse, Zero Extra Inference)

Candidates outside the reranked prefix keep their exact original relative ordering.

| Task | Config | Top-10 nDCG@10 | Top-20 nDCG@10 | Top-30 nDCG@10 | Top-50 nDCG@10 | Best Depth |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Patent controlled | `bm25` | `0.6991` | **`0.7077`** | `0.7055` | `0.6804` | **Top-20** |
| Patent controlled | `hybrid_qwen3` | `0.6998` | **`0.7236`** | `0.7100` | `0.6860` | **Top-20** (`P@10=0.3720`, `R@10=0.5582`) |
| Patent controlled | `hybrid_embeddinggemma` | `0.7057` | **`0.7068`** | `0.6962` | `0.6751` | **Top-20** |
| Element | `qwen3` | `0.8098` | `0.8244` | **`0.8252`** | `0.8164` | **Top-30** |
| Element | `hybrid_qwen3` | `0.8301` | **`0.8339`** | `0.8256` | `0.8306` | **Top-20** |
| Element | `hybrid_embeddinggemma` | `0.8056` | **`0.8352`** | `0.8251` | `0.8266` | **Top-20** |

**Standout finding:** Prefix reranking at **Top-20 outperformed full Top-50 reranking on 5 of 6 configurations** while requiring **60% fewer Cross-Encoder pairs**.

---

## 24. Performance & Computational Cost

- **Offline benchmark:** Final resume scored `979` remaining unique entries in `139` API calls (`147.684s`, `0` errors, `0` retries, `14,021` cache hits, `0.280s` cold median / `6.711s` P95 element batch latency). Total distinct cached entries: `4,105`. Offline wall-clock time is **not** online RAG latency.
- **Separate synthetic uncached depth latency probe** (`NVIDIA L4`, `FP16`, `batch_size=16`, 2 trials/depth, zero patent text):

| Depth | Element-like Trials (s) | Patent-like Trials (s) |
| --- | --- | --- |
| Top-10 | `8.1181`, `0.2771` | `0.3379`, `0.3640` |
| Top-20 | `0.5499`, `15.6407` | `0.6419`, `0.7121` |
| Top-30 | `3.5416`, `0.6273` | `1.9328`, `15.9085` |
| Top-50 | `2.0885`, `2.1171` | `4.5521`, `1.4452` |

Non-spiked latencies show **Top-20 (`~0.55–0.71s`) is ~2.5–3× faster than Top-50 (`~1.45–2.12s`)**, though ephemeral Cloudflare quick tunnels exhibit occasional `8–16s` tail spikes. Combined with Phase 3.2 L4 embedding latency (`~0.53–0.62s`), estimated clean online Hybrid + Top-20 reranking latency is roughly **`~1.1–1.3s` per query** (explicitly an estimate, not a measured end-to-end production trace).

---

## 25. Statistical Uncertainty (Paired Bootstrap 95% CIs, `seed=42`, `n=2000`)

| Task | Config | n | Mean Δ nDCG@10 | 95% CI Low | 95% CI High | Wins / Ties / Losses |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Patent controlled | `bm25` | `25` | `-0.0204` | `-0.0683` | `+0.0257` | `10 / 1 / 14` |
| Patent controlled | `hybrid_qwen3` | `25` | `+0.0215` | `-0.0400` | `+0.0811` | `13 / 1 / 11` |
| Patent controlled | `hybrid_embeddinggemma` | `25` | `-0.0272` | `-0.0701` | `+0.0146` | `8 / 1 / 16` |
| Patent AI-E2E | `bm25` | `5` | `+0.0155` | `-0.0526` | `+0.1108` | `2 / 0 / 3` |
| Patent AI-E2E | `hybrid_qwen3` | `5` | `+0.0136` | `-0.1380` | `+0.1918` | `2 / 0 / 3` |
| Patent AI-E2E | `hybrid_embeddinggemma` | `5` | `-0.0562` | `-0.2346` | `+0.0988` | `2 / 0 / 3` |
| Element | `qwen3` | `70` | `+0.0133` | `-0.0441` | `+0.0675` | `19 / 31 / 20` |
| Element | `hybrid_qwen3` | `70` | `+0.0024` | `-0.0409` | `+0.0411` | `18 / 36 / 16` |
| Element | `hybrid_embeddinggemma` | `70` | `+0.0136` | `-0.0358` | `+0.0659` | `22 / 26 / 22` |

**Every single 95% confidence interval spans `0.0`.** Neither Top-50 gains nor regressions reach statistical significance on the current provisional sample sizes.

---

## 26. Limitations

1. **Provisional labels only:** `0` human-confirmed relevance judgments exist; all metrics reflect AI-assisted provisional `retrieval_qrels_v3`.
2. **Unavailable extended server telemetry:** The active Colab server returned `model_revision: null`, `gpu_memory_allocated_mb: null`, `server_inference_seconds: null`, and omitted separate `query_token_length` / `candidate_token_length` / `telemetry_source` fields.
3. **Ephemeral Cloudflare Quick Tunnels:** Two drops (`WinError 10060`, `HTTP 530`) and `8–16s` tail spikes impacted wall-clock measurement; production deployment requires persistent authenticated hosting.
4. **Disabled tunnel auth during benchmark:** `auth_required` was `false`; only `all_elements` / `name_only` representations were transmitted (`0` full specs, `0` claims, `0` Tanım).
5. **Statistical power:** `n=25` controlled patent and `n=5` AI-generated queries produce wide CIs.

---

## 27. Pending Human Validation

Blinded UTF-8-SIG review sheets are ready under gitignored `evaluations/retrieval/phase_3_4/cross_encoder_v1/{patent_level,element_level}/human_review.csv` (`2,020` patent + `3,355` element rows, `human_review_status="pending"`). Final production selection requires domain expert adjudication.

---

## 28. Architecture Decisions & Rationale

- **Provider-independent `RerankerProvider` abstraction** (`packages/models/rerankers/`): allows swapping future rerankers without touching retrieval or evaluation code.
- **Standalone port-8001 server:** isolates reranker lifecycle and VRAM from the live port-8000 embedding server.
- **URL-independent content-hashed atomic cache + intra-query dedup:** survived two tunnel drops with zero lost pairs and cut `15,000` requested pairs to `4,105` model calls (`72.6%` savings).
- **No silent score fallback:** timeouts/HTTP errors preserve checkpoint and halt explicitly rather than substituting cosine/BM25 scores.

---

## 29. Reproducibility Instructions

```powershell
# 1. Verify endpoints & synthetic smoke test
.venv\Scripts\python.exe -m packages.evaluation.reranker_benchmark smoke-test

# 2. Check recovery checkpoint
.venv\Scripts\python.exe -m packages.evaluation.reranker_benchmark checkpoint-audit

# 3. Run / resume authorized live scoring
.venv\Scripts\python.exe -m packages.evaluation.reranker_benchmark run-rerank --authorized-remote-candidates --batch-size 16

# 4. Evaluate fairly against qrels_v3 & generate SVG charts
.venv\Scripts\python.exe -m packages.evaluation.reranker_benchmark evaluate --env-file .env
```

Generated gitignored visualizations under `evaluations/retrieval/phase_3_4/cross_encoder_v1/charts/`: `patent_before_after_metrics.svg`, `element_before_after_metrics.svg`, `element_category_ndcg10_delta.svg`, `query_wins_losses_ties.svg`, `depth_sensitivity_quality_cost.svg`, `latency_distribution.svg`, `cache_reuse_savings.svg`.

---

## 30. Recommendations & Answers to Key Phase 3.4 Questions

1. **Does BGE improve patent-level retrieval?** Not at Top-50 overall on the strongest baseline (`hybrid_embeddinggemma`: `-0.0272`, `bm25`: `-0.0204`), though it helped `hybrid_qwen3` (`+0.0215`) and **Top-20 prefix reranking improved all 3 patent configs** (`hybrid_qwen3` peaked at **`0.7236`**).
2. **Does BGE improve element-level retrieval?** Marginally and positively across all 3 generators at Top-50 (`qwen3`: `+0.0133`, `hybrid_qwen3`: `+0.0024`, `hybrid_embeddinggemma`: `+0.0136`), though all 95% CIs cross `0.0`.
3. **Which retrieval method benefits most?** `hybrid_qwen3` at patent-level (Top-20 `+0.0590`, Top-50 `+0.0215`) and `hybrid_embeddinggemma` at element-level (Top-20 `+0.0222`, Top-50 `+0.0136`).
4. **Best method WITHOUT BGE?** Patent: `hybrid_embeddinggemma` (`0.7023`). Element: `hybrid_qwen3` (`0.8281`).
5. **Best method WITH BGE?** Top-50: Patent `hybrid_qwen3 + BGE` (`0.6860`, below Gemma-2 RRF baseline `0.7023`); Element `hybrid_qwen3 + BGE` (`0.8306`). Top-20 prefix: Patent `hybrid_qwen3 + BGE@20` (**`0.7236`**); Element `hybrid_embeddinggemma + BGE@20` (**`0.8352`**).
6. **Does BGE reduce generic BM25 terminology errors?** Partially — it removed `99–106` non-relevant items from patent Top-10 and `115–138` from element Top-10, while also demoting some relevant items when reranking deep (Top-50) pools.
7. **Does BGE improve semantic-equivalent matching?** **Yes** on `hybrid_qwen3` element-level (`+0.0478` nDCG@10) and `abbreviation_or_spelling_variation` (`+0.0695`, MRR `1.0000`).
8. **Does BGE introduce new regressions?** **Yes**, notably `specific_component` (`-0.1126`, led by `EQ040`) and patent Top-50 (`PQ024` `-0.2318`, `PQ025` `3 → 18`).
9. **Is additional latency justified?** **Top-50: No** (adds ~1.5–2.1s clean latency while hurting patent baselines). **Top-20: Promising** (~0.55–0.71s clean latency, highest observed `nDCG@10` on both tasks), **pending human validation and Phase 3.5 contextual testing**.
10. **Is Top-50 reranking necessary?** **No** — Top-20 beat Top-50 on 5 of 6 configurations.
11. **Is Top-20 or Top-30 sufficient?** **Top-20** was the consistent optimum across both patent-level and element-level hybrid generators (`60%` fewer pairs than Top-50).
12. **Different strategies per task?** Likely yes — patent-level shows higher sensitivity to deep distractors and benefits most from tight Top-20 prefix reranking (or pure `hybrid_embeddinggemma` fallback), whereas element-level benefits broadly from hybrid + Top-20 reranking.
13. **Is conditional reranking worth investigating?** **Yes** — invoking Cross-Encoder reranking only for non-exact queries (e.g., abbreviations, semantic equivalents, ambiguous terms) avoids wasting latency on `exact_element_name` (`1.0000` ceiling).
14. **Which findings need expert validation?** All `5,375` provisional `qrels_v3` labels — especially Grade 2 vs Grade 3 patent distinctions (`12` Grade 3 items) and `specific_component` regressions like `EQ040`.
15. **What should Phase 3.5 investigate?** **Contextual Representation Ablation** — comparing `name_only` vs `name_definition` vs `name_definition_title` vs `full_context` (element-level) and `all_elements` vs `title_all_elements` (patent-level), plus RRF+Cross-Encoder score fusion and conditional routing, without altering Phase 3.4 baselines.
