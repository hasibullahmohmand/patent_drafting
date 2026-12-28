# Phase 2 Authoritative Evaluation Results (Experiments A–D)

All metrics below were extracted directly from the saved JSON evaluation artifacts under `evaluations/unsur_extraction/`. **F2-scores** ($\beta = 2$, weighting Recall twice as heavily as Precision to align with ARIES's high-recall assistant design) were computed from the unrounded TP/FP/FN counts using:

$$F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}$$

> **Provisional Adjudication Notice:** All contextual semantic metrics (**TP, Precision, Recall, F1, F2**) are **provisional (`human_review_status = pending`)**. Human-confirmed metrics remain **`pending`** across all four experiments until expert adjudication of the UTF-8-SIG review CSVs is complete.

---

## 1. Aggregate Comparison Table (Experiments A–D)

| Metric | Exp A: Text v1 (Dev, `n=3`) | Exp B: MM v1 (Dev, `n=3`) | Exp C: MM v2 (Dev, `n=3`) | Exp D: MM v2 (Held-out, `n=2`) |
|---|---:|---:|---:|---:|
| Patents | `P0257, P0485, P0271` | `P0257, P0485, P0271` | `P0257, P0485, P0271` | `P0209, P0262` |
| Expert Elements | 41 | 41 | 41 | 45 |
| AI Elements | 35 | 45 | 42 | 35 |
| **Exact Match (Micro)** TP / FP / FN | 2 / 33 / 39 | 4 / 41 / 37 | 5 / 37 / 36 | 6 / 29 / 39 |
| Exact Micro Precision | `0.0571` | `0.0889` | `0.1190` | **`0.1714`** |
| Exact Micro Recall | `0.0488` | `0.0976` | `0.1220` | **`0.1333`** |
| Exact Micro F1 | `0.0526` | `0.0930` | `0.1205` | **`0.1500`** |
| Exact Micro F2 | `0.0503` | `0.0957` | `0.1214` | **`0.1395`** |
| Exact Macro P / R / F1 / F2 | `0.0519` / `0.0470` / `0.0493` / `0.0479` | `0.1000` / `0.1167` / `0.1076` / `0.1128` | `0.1432` / `0.1470` / `0.1449` / `0.1461` | `0.1750` / `0.1340` / `0.1515` / `0.1404` |
| **Strict Semantic (Micro, prov.)** TP / FP / FN | 21 / 14 / 20 | 27 / 18 / 14 | 28 / 14 / 13 | 23 / 12 / 22 |
| Semantic Micro Precision | `0.6000` | `0.6000` | **`0.6667`** | `0.6571` |
| Semantic Micro Recall | `0.5122` | `0.6585` | **`0.6829`** | `0.5111` |
| Semantic Micro F1 | `0.5526` | `0.6279` | **`0.6747`** | `0.5750` |
| Semantic Micro F2 | `0.5276` | `0.6459` | **`0.6796`** | `0.5349` |
| Semantic Macro P / R / F1 / F2 | `0.6233` / `0.5152` / `0.5620` / `0.5326` | `0.6107` / `0.6924` / `0.6480` / `0.6737` | `0.6823` / `0.7091` / `0.6940` / `0.7026` | `0.6417` / `0.5030` / `0.5631` / `0.5253` |
| **Human-Confirmed Semantic** | `pending` | `pending` | `pending` | `pending` |
| Partial Matches | 2 | 0 | 0 | 0 |
| Granularity Differences | 3 | 3 | 3 | 1 |
| Excluded Expert Elements | 7 | 4 | 3 | 1 |
| Completely Missed Expert Elements | 8 | 7 | 7 | 20 |
| Additional Supported AI Elements | 7 | 10 | 11 | 12 |
| Redundant AI Elements | 4 | 6 | 2 | **0** |
| Unsupported AI Elements | **0** | **0** | **0** | **0** |

### Why Exact Match Differs So Sharply From Semantic Match

Exact normalized string matching treats benign patent-drafting terminology shifts (e.g., retaining a descriptive modifier, choosing a Turkish synonym, or using a more specific noun for the same physical part) as **both** a false positive and a false negative. For example, in Experiment A, `19/21` strict semantic TPs failed exact matching solely because of terminology/abstraction differences—meaning Exact Micro F1 (`0.0526`) understated real conceptual recovery by **more than 10×** (Semantic Micro F1 `0.5526`). Both metrics are preserved because exact match tracks claim-ready naming alignment while strict semantic match tracks technical concept recovery.

---

## 2. Source-Availability Recall Breakdown (Explicit Denominators)

| Recall Subset | Exp A (Text v1) | Exp B (MM v1) | Exp C (MM v2 Dev) | Exp D (MM v2 Held-out) |
|---|---:|---:|---:|---:|
| Overall Expert-Reference Recall | `0.5122` (`21/41`) | `0.6585` (`27/41`) | `0.6829` (`28/41`) | `0.5111` (`23/45`) |
| Text-Available Recall *(incl. `combined`)* | `0.6000` (`21/35`) | `0.7714` (`27/35`) | `0.8000` (`28/35`) | `0.7200` (`18/25`) |
| All Source-Available Recall *(text + `image_only`)* | `0.5526` (`21/38`) | `0.7105` (`27/38`) | **`0.7368` (`28/38`)** | **`0.7188` (`23/32`)** |
| `image_only` Recall | `0.0000` (`0/3`) | `0.0000` (`0/3`) | `0.0000` (`0/3`) | **`0.7143` (`5/7`)** |
| `final_spec_only` Expert Elements | 3 (`7.3%`) | 3 (`7.3%`) | 3 (`7.3%`) | **13 (`28.9%`)** |

**Key Generalization Finding:** The `-17.18 pp` drop in overall Semantic Recall from Exp C (`0.6829`) to Exp D (`0.5111`) is **almost entirely explained by drafting-stage additions** (`13/45 = 28.9%` `final_spec_only` in Held-out vs. `3/41 = 7.3%` in Dev). On source-available elements, Held-out Recall (`0.7188`) and Precision (`0.6571`) remained within **`-1.80 pp`** and **`-0.96 pp`** of Development!

---

## 3. Per-Patent Results (Exact & Provisional Strict Semantic)

| Exp | Patent | Exp | AI | Ex TP/FP/FN | Ex P | Ex R | Ex F1 | Ex F2 | Sem TP/FP/FN | Sem P | Sem R | Sem F1 | Sem F2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | `P0257` | 20 | 18 | 1 / 17 / 19 | `0.0556` | `0.0500` | `0.0526` | `0.0510` | 10 / 8 / 10 | `0.5556` | `0.5000` | `0.5263` | `0.5102` |
| **A** | `P0485` | 11 | 10 | 1 / 9 / 10 | `0.1000` | `0.0909` | `0.0952` | `0.0926` | 6 / 4 / 5 | `0.6000` | `0.5455` | `0.5714` | `0.5556` |
| **A** | `P0271` | 10 | 7 | 0 / 7 / 10 | `0.0000` | `0.0000` | `0.0000` | `0.0000` | 5 / 2 / 5 | `0.7143` | `0.5000` | `0.5882` | `0.5319` |
| **B** | `P0257` | 20 | 20 | 1 / 19 / 19 | `0.0500` | `0.0500` | `0.0500` | `0.0500` | 11 / 9 / 9 | `0.5500` | `0.5500` | `0.5500` | `0.5500` |
| **B** | `P0485` | 11 | 13 | 0 / 13 / 11 | `0.0000` | `0.0000` | `0.0000` | `0.0000` | 8 / 5 / 3 | `0.6154` | `0.7273` | `0.6667` | `0.7018` |
| **B** | `P0271` | 10 | 12 | 3 / 9 / 7 | `0.2500` | `0.3000` | `0.2727` | `0.2885` | 8 / 4 / 2 | `0.6667` | `0.8000` | `0.7273` | `0.7692` |
| **C** | `P0257` | 20 | 19 | 1 / 18 / 19 | `0.0526` | `0.0500` | `0.0513` | `0.0505` | 12 / 7 / 8 | `0.6316` | `0.6000` | `0.6154` | `0.6061` |
| **C** | `P0485` | 11 | 13 | 1 / 12 / 10 | `0.0769` | `0.0909` | `0.0833` | `0.0877` | 8 / 5 / 3 | `0.6154` | `0.7273` | `0.6667` | `0.7018` |
| **C** | `P0271` | 10 | 10 | 3 / 7 / 7 | `0.3000` | `0.3000` | `0.3000` | `0.3000` | 8 / 2 / 2 | `0.8000` | `0.8000` | `0.8000` | `0.8000` |
| **D** | `P0209` | 21 | 15 | 3 / 12 / 18 | `0.2000` | `0.1429` | `0.1667` | `0.1515` | 8 / 7 / 13 | `0.5333` | `0.3810` | `0.4444` | `0.4040` |
| **D** | `P0262` | 24 | 20 | 3 / 17 / 21 | `0.1500` | `0.1250` | `0.1364` | `0.1293` | 15 / 5 / 9 | `0.7500` | `0.6250` | `0.6818` | `0.6466` |

- **Held-out Semantic F1 Range:** min `0.4444` (`P0209`), max `0.6818` (`P0262`).

---

## 4. Textual & Visual Evidence and Hierarchy Validation

| Metric | Exp A (Text v1) | Exp B (MM v1) | Exp C (MM v2 Dev) | Exp D (MM v2 Held-out) |
|---|---:|---:|---:|---:|
| Total Evidence Items | 55 | 57 | 65 | 49 |
| Verified Text Quotes | 55 | 57 | 48 | 32 |
| Verified Visual Refs | 0 | 20 | 24 | 20 |
| Invalid Document Refs | 0 | 0 | 0 | 0 |
| Invalid Image Refs | 0 | 0 | 0 | **1**\* |
| Mean Quote Verification Rate | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| All AI Hierarchies Valid | `True` | `True` | `True` | `True` |
| Source-Supported AI Elements (semantic) | `35/35` (`100%`) | `45/45` (`100%`) | `42/42` (`100%`) | `35/35` (`100%`) |

\* In Experiment D (`P0262`), one element emitted a `combined` evidence record pairing a valid text quote from `P0262-NOTES` with a valid image ID belonging to `P0262-BBF`. Zero hallucinated or nonexistent image IDs occurred.

---

## 5. Token Usage, Latency, Reliability & Cost

| Metric | Exp A: Text v1 | Exp B: MM v1 | Exp C: MM v2 Dev | Exp D: MM v2 Held-out |
|---|---:|---:|---:|---:|
| API Calls | 6 | 6 | 6 | 4 |
| Unique Images / Attachments | 0 / 0 | 21 / 42 | 21 / 42 | 12 / 24 |
| Input Tokens | 16,926 | 66,166 | 70,468 | 41,345 |
| Cached Input Tokens | 3,020 | 3,182 | 36,048 | 6,012 |
| Output Tokens *(incl. reasoning)* | 13,469 | 16,467 | 16,374 | 11,339 |
| Reasoning Tokens | 1,305 | 572 | 772 | 587 |
| Total Latency (s) | `215.13` | `209.82` | `205.02` | `139.42` |
| Avg Latency / Patent (s) | `71.71` | `69.94` | `68.34` | `69.71` |
| Retries / Validation Failures | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Estimated Cost (USD) | `$0.081402` | `$0.145478` | `$0.118092` | `$0.092329` |
| Avg Cost / Patent (USD) | `$0.027134` | `$0.048493` | `$0.039364` | `$0.046164` |

*(Total Phase 2 API spend across all 4 experiments and 22 calls: **`$0.437301`**. Cost variance between Exp B, C, and D is strongly influenced by prompt-prefix caching.)*

---

## 6. Automated Unit & Regression Test Results

Verified after Phase 2.5 (zero network calls in unit tests):

| Test Suite | Passed / Total | Coverage Highlights |
|---|---:|---|
| `tests/unit/evaluation/` | **34 / 34** | OpenAI adapter, cost & strict schema rules, anti-leakage guards, multimodal schemas/messages, `v1`/`v2` prompt hashes & anti-overfitting, manifest separation, 3-experiment & Dev-vs-Held-out reporting. |
| `tests/unit/graphs/` | **12 / 12** | LangGraph topology, intake validation, Turkish normalization, HITL `approve`/`revise`/`cancel` routing, inline overrides. |
| `tests/unit/rag/` | **23 / 23** | Phase 1 regression checks (preprocessing, pgvector formatting, embedding bundles, repository idempotency). |
| **Total** | **69 / 69** | Zero regressions introduced into Phase 1 infrastructure. |

---

## 7. Phase 2.6 / 2.6.1 — Experiment E (`Multimodal v2 + Araştırma Raporu`, Provisional)

Controlled addition of pre-drafting EPC Art. 54/56 patentability search reports (`Araştırma Raporu`, cover PII tables stripped) using the **exact same frozen Prompt v2** (`SHA-256: 213129b7a319e8de7868d63cb3ba8774a3dc169b27283e792be3af2eb424bd10`), `gpt-6.1-terra` (`reasoning_effort=medium`), and identical pre-drafting images (`21` Dev, `12` Held-out). `P0262` additionally attached `P0262-SEARCH-NOTES` (`0` citations).

> **Provisional Notice:** Human review remains **`pending`** (`human_confirmed_metrics = null`). Zero prior-art contamination was observed across all `31` search-report evidence references.

### A. Ground Truth B (`application_as_filed.pdf`) — Experiments C/D vs. E

| Metric | Exp C (Dev, no report) | Exp E-Dev (+report) | Exp D (Held-out, no report) | Exp E-Held-out (+report) | E All-5 Combined *(non-held-out)* |
|---|---:|---:|---:|---:|---:|
| Expert / AI Elements | `41 / 42` | `41 / 50` | `45 / 35` | `45 / 41` | `86 / 91` |
| Exact Micro F1 | `0.1205` | `0.0659` | `0.1500` | `0.0698` | `0.0678` |
| Semantic Micro TP / FP / FN | `28 / 14 / 13` | `27 / 23 / 14` | `23 / 12 / 22` | `24 / 17 / 21` | `51 / 40 / 35` |
| Semantic Micro Precision | `0.6667` | `0.5400` | `0.6571` | `0.5854` | `0.5604` |
| Semantic Micro Recall | `0.6829` | `0.6585` | `0.5111` | **`0.5333`** | `0.5930` |
| Semantic Micro F1 | `0.6747` | `0.5934` | `0.5750` | `0.5581` | `0.5763` |
| Semantic Micro F2 | `0.6796` | `0.6308` | `0.5349` | **`0.5430`** | `0.5862` |
| Original Source-Avail Recall | `0.7368` (`28/38`) | `0.7105` (`27/38`) | `0.7188` (`23/32`) | `0.7188` (`23/32`) | `0.7143` (`50/70`) |
| Expanded Source-Avail Recall | `0.7368` (`28/38`) | `0.7105` (`27/38`) | `0.7188` (`23/32`) | **`0.7273` (`24/33`)** | `0.7183` (`51/71`) |
| Newly Report-Available Recall | `n/a` | `0.0000` (`0/0`) | `n/a` | `1.0000` (`1/1`) | `1.0000` (`1/1`) |
| Redundant / Unsupported AI | `2 / 0` | `5 / 0` | `0 / 0` | `2 / 0` | `7 / 0` |
| Total Latency (s) | `205.0` | `240.0` | `139.4` | `170.3` | `410.3` |
| Estimated Cost (USD) | `$0.118092` | `$0.183883` | `$0.092329` | `$0.124888` | `$0.308771` |

*(Combined extra API cost across all 5 patents vs. C+D: `+$0.098349`, `+46.7%`, partially driven by lower Dev prompt-prefix caching: `36,048 → 6,012` cached tokens. `0` retries and `0` validation failures.)*

### B. Ground Truth A (Excel `all_elements`) — Separate Metrics (Exp E)

`P0271` is unavailable in the TUSAŞ Excel corpus. Discrepancies vs. Ground Truth B stem from top-level invention names (`P0257`: 19 vs. 20, `P0485`: 10 vs. 11, `P0209`: 19 vs. 21) and drafting sub-labels/angles (`P0262`: 17 vs. 24).

| Patent | Excel Count | AI Count | Exact TP / FP / FN | Exact F1 | Sem TP / FP / FN *(prov.)* | Sem P | Sem R | Sem F1 | Sem F2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0257` | `19` | `20` | `1 / 19 / 18` | `0.0513` | `12 / 8 / 7` | `0.6000` | `0.6316` | `0.6154` | `0.6250` |
| `P0485` | `10` | `21` | `1 / 20 / 9` | `0.0645` | `5 / 16 / 5` | `0.2381` | `0.5000` | `0.3226` | `0.4098` |
| `P0271` | *unavailable* | — | — | — | — | — | — | — | — |
| `P0209` | `19` | `21` | `1 / 20 / 18` | `0.0500` | `7 / 14 / 12` | `0.3333` | `0.3684` | `0.3500` | `0.3608` |
| `P0262` | `17` | `20` | `2 / 18 / 15` | `0.1081` | `13 / 7 / 4` | `0.6500` | `0.7647` | `0.7027` | `0.7386` |

### C. Product Decision on `Araştırma Raporu`

**Recommendation: Optional contextual input when available (with provenance & section guards), NOT mandatory by default.**
- It recovered genuine missing concepts on Held-out (`P0209`: hex tool opening, structural stopper, vertical motion plane; `P0262`: body context via CAD image; `P0257`: guide channel), raising Held-out F2 (`0.5349 → 0.5430`) with zero prior-art contamination.
- However, detailed prose on component faces/halves triggered severe over-splitting on `P0485` (`13 → 21` AI elements, `+5` redundant), dropping Dev F2 (`0.6796 → 0.6308`), combined Precision (`-10.19 pp`), and raising API cost (`+46.7%`).
- Prompt `v3` design is intentionally deferred until human adjudication of the Phase 2.6.1 CSVs completes.

### D. Future Evaluation Candidate (`P0400`)

`P0400` (`15` Excel `all_elements`, `13` A/B rows) is **excluded** from the paired C/D vs. E comparison because its raw pre-drafting source files are not yet placed under `data/evaluation/`. It should be run as a paired before/after case once verified.
