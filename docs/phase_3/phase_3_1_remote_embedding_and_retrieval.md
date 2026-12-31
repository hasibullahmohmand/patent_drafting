# Phase 3.1 — Remote Embedding Service Integration and Semantic Retrieval

Phase 3.1 integrates the local ARIES Patent Drafting Assistant (`PostgreSQL + pgvector`) with a remote Google Colab HTTP embedding service hosting all **3 active embedding models**, without downloading or running embedding model weights locally.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    subgraph Local["Local ARIES Workspace (Windows)"]
        WF["Phase 2 LangGraph Workflow\n(BBF + Images -> Analysis -> Unsur -> HITL)"]
        Boundary["HITL Boundary\nextract_approved_element_names()\n(review_status='approved' only)"]
        Svc["SemanticRetrievalService\npackages/rag/retrieval.py"]
        Provider["RemoteEmbeddingProvider\npackages/models/embeddings/remote_provider.py"]
        PG[("PostgreSQL + pgvector\n(127.0.0.1:5433 / patent_rag)\nExact KNN <=> cosine distance")]
        WF --> Boundary --> Svc
        Svc --> Provider
        Svc --> PG
    end

    subgraph Tunnel["HTTPS Tunnel (Ephemeral)"]
        CF["Cloudflare Quick Tunnel\n*.trycloudflare.com"]
    end

    subgraph Colab["Google Colab Runtime (CPU)"]
        API["FastAPI + uvicorn (127.0.0.1:8000)\n/health, /v1/models, /v1/embeddings,\n/embed, /api/tags, /api/show, /api/embed"]
        M1["Qwen3-Embedding-0.6B (1024d)"]
        M2["PatentSBERTa (768d)"]
        M3["EmbeddingGemma-2 (768d)"]
        API --> M1
        API --> M2
        API --> M3
    end

    Provider -- "HTTPS POST /v1/embeddings\n(input_type='raw', fp32 L2-norm)" --> CF --> API
```

- **No local model weights** are downloaded or loaded in `.venv`.
- **Single source of truth for prompt formatting:** `RemoteHttpEmbedder` applies exact repository prefixes (`_format_qwen_query`, `_format_gemma_document`, `_format_gemma_query`) locally and sends `input_type="raw"` to the remote server so formatting is never double-applied.
- **No silent fallback:** unavailable models, mismatched dimensions, non-finite values, or unexpected returned model identifiers raise explicit typed exceptions.
- **Exact KNN only:** no HNSW or IVFFlat indexes were added; existing vectors remain untouched.

---

## 2. Read-Only PostgreSQL Database Audit

Audited against `postgresql://127.0.0.1:5433/patent_rag` (read-only):

| Table | Row Count | Notes |
| --- | ---: | --- |
| `patents` | `352` | Unique `file_name`, `all_elements TEXT[]`, `all_elements_source` |
| `patent_elements` | `5,796` | Unique `(patent_id, reference_number, element_name)` |
| `element_definitions` | `9,184` | Unique `(element_id, definition_hash)` + `source_provenance` JSONB |
| `element_synonyms` | `0` | Empty (not populated yet) |
| `embedding_models` | `6` | **3 active HF models** with full coverage + **3 inactive rows (`0` vectors)** |
| `embedding_representations` | `7` | `5` `definition`-scoped + `2` `patent`-scoped |
| `definition_embeddings` | `137,760` | `9,184 × 5 reps × 3 active models` |
| `patent_embeddings` | `2,112` | `352 × 2 reps × 3 active models` |

*(Actual database counts exceed the earlier snapshot of 5 models / 5 representations / 91,840 definition vectors because ARIES Phase 1 already added `patent_embeddings` and backfilled all 3 active HuggingFace models across all 7 representations.)*

### Registered Embedding Models (`embedding_models`)

| DB `id` | Model Key | `name` / `version` | Quant | Dims | Runtime | `definition_embeddings` | `patent_embeddings` | Runtime Status |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | --- |
| `1` | `qwen3-embedding-0.6b` | `Qwen3-Embedding-0.6B` / `qwen3-embedding:0.6b` | `q8_0` | `1024` | `ollama` | `0` | `0` | Registered, unavailable |
| `2` | `embeddinggemma-2` | `EmbeddingGemma-2` / `embeddinggemma-2` | `q8_0` | `768` | `ollama` | `0` | `0` | Registered, unavailable |
| `3` | `patentsberta` | `PatentSBERTa` / `AI-Growth-Lab/PatentSBERTa` | `fp32` | `768` | `sentence_transformers` | `0` | `0` | Registered, unavailable |
| `7` | `qwen3-embedding-0.6b-hf-fp16` | `Qwen3-Embedding-0.6B` / `Qwen/Qwen3-Embedding-0.6B` | `fp16` | `1024` | `sentence_transformers` | `45,920` | `704` | **Active (remote)** |
| `9` | `patentsberta-fp16` | `PatentSBERTa` / `AI-Growth-Lab/PatentSBERTa` | `fp16` | `768` | `sentence_transformers` | `45,920` | `704` | **Active (remote)** |
| `10` | `embeddinggemma-2-hf-fp32` | `EmbeddingGemma-2` / `google/embeddinggemma-2` | `fp32` | `768` | `sentence_transformers` | `45,920` | `704` | **Active (remote)** |

### Registered Representations (`embedding_representations`)

| DB `id` | Name | Version | Scope | Template | Vectors per Active Model |
| ---: | --- | ---: | --- | --- | ---: |
| `1` | `name_only` | `1` | `definition` | `Unsur İsmi: {element_name}` | `9,184` |
| `2` | `name_definition` | `1` | `definition` | `Unsur İsmi: {element_name}\nTanım: {definition}` | `9,184` |
| `3` | `name_definition_title` | `1` | `definition` | `Tarifname Başlığı: {title}\nUnsur İsmi: {element_name}\nTanım: {definition}` | `9,184` |
| `4` | `name_definition_elements` | `1` | `definition` | `Unsur İsmi: {element_name}\nTanım: {definition}\nTarifnamede Geçen Tüm Unsurlar: {all_elements}` | `9,184` |
| `5` | `full_context` | `1` | `definition` | `Tarifname Başlığı: {title}\nUnsur İsmi: {element_name}\nTanım: {definition}\nTarifnamede Geçen Tüm Unsurlar: {all_elements}` | `9,184` |
| `28` | `all_elements` | `1` | `patent` | `Unsurlar: {all_elements}` | `352` |
| `29` | `title_all_elements` | `1` | `patent` | `Başlık: {title}\nUnsurlar: {all_elements}` | `352` |

**Patent-level & name-only audit conclusions:**
- An independent patent-level Unsur-list representation **already exists**: `id=28` (`all_elements`, `scope='patent'`, `Unsurlar: {all_elements}`) with complete coverage (`352 × 3 = 1,056` vectors). No schema change or bulk regeneration was required.
- An independent element name-only representation **already exists**: `id=1` (`name_only`, `scope='definition'`, `Unsur İsmi: {element_name}`) with complete coverage (`9,184 × 3 = 27,552` vectors).
- Existing indexes: B-tree indexes on `(model_id, representation_id)` for both `definition_embeddings` and `patent_embeddings`, plus unique constraints and triggers (`validate_embedding_dimensions()`, `validate_patent_embedding_scope()`). No HNSW/IVFFlat indexes exist.
- Distance metric: pgvector cosine distance (`<=>`), exposed as `cosine_distance` and `cosine_similarity = 1.0 - cosine_distance`.

---

## 3. Actual Google Colab Remote API Contract

Hosted via FastAPI + `uvicorn` (`127.0.0.1:8000`) and exposed over HTTPS via Cloudflare Quick Tunnel (`cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate`).

- **Base URL:** configured dynamically via `EMBEDDING_API_BASE_URL` in `.env` (never hardcoded in source).
- **Verified session URL (ephemeral):** `https://lines-resumes-article-success.trycloudflare.com` (Colab **CPU** runtime, `Python 3.13.18`, `PyTorch 2.14.1+cpu`).
- **Authentication:** optional `Authorization: Bearer <EMBEDDING_API_KEY>` when `EMBEDDING_API_KEY` is set in both Colab and `.env` (disabled when unset).
- **Endpoints:**
  - `GET /health` → `{"status": "ok", "device": "cpu"|"cuda", "gpu": str|null, "loaded_models": {...}, "failed_models": {...}}`
  - `GET /v1/models` → OpenAI-compatible model listing.
  - `POST /v1/embeddings` → request `{"model": str, "input": str | list[str], "input_type": "raw"|"document"|"query", "instruction": str|null, "normalize": bool}`; response `{"object": "list", "data": [{"object": "embedding", "index": int, "embedding": list[float]}], "model": canonical_key, "usage": {"prompt_tokens": 0, "total_tokens": 0}}`.
  - `POST /embed` → convenience endpoint returning `{"model", "dimensions", "embeddings"}`.
  - `GET /api/tags`, `POST /api/show`, `POST /api/embed` → Ollama-compatible endpoints.
- **Error format:** FastAPI HTTP `404` (unknown model), `503` (unloaded model), `401` (invalid/missing Bearer token), `500` (non-finite or zero-norm output).
- **Colab notebook URL rejection:** `validate_embedding_endpoint_url()` explicitly rejects `colab.research.google.com`, `colab.sandbox.google.com`, `.ipynb`, and `/drive/` URLs.

---

## 4. Model Compatibility Report

Verified against `GET /health` and by re-embedding 3 stored PostgreSQL samples remotely for both `all_elements` (`patent_embeddings`) and `name_only` (`definition_embeddings`).

| Model Key | HF Model ID | DB `id` | Dims | Quant (DB / Remote CPU) | Max Tokens | Doc Prefix | Query Prefix | `all_elements` Mean Cos Sim | `name_only` Mean Cos Sim | Max Abs Diff |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | ---: | ---: | ---: |
| `qwen3-embedding-0.6b-hf-fp16` | `Qwen/Qwen3-Embedding-0.6B` | `7` | `1024` | `fp16` GPU / `bf16` CPU | `32768` | Raw text | `Instruct: <task>\nQuery: <text>` | **`0.999821`** | **`0.999835`** | `0.002962` |
| `patentsberta-fp16` | `AI-Growth-Lab/PatentSBERTa` | `9` | `768` | `fp16` GPU / `fp32` CPU | `512` | Raw text | Raw text (symmetric) | **`0.999999`** | **`0.999999`** | `0.000248` |
| `embeddinggemma-2-hf-fp32` | `google/embeddinggemma-2` | `10` | `768` | `fp32` GPU / `bf16` CPU | `2048` | `title: none \| text: <text>` | `task: search result \| query: <text>` | **`0.999961`** | **`0.999948`** | `0.001965` |

- **Precision note:** On CPU, `sentence-transformers` loads `Qwen/Qwen3-Embedding-0.6B` and `google/embeddinggemma-2` in their native `bfloat16` weights (producing raw norms `1.002131` and `0.998121`). The server casts outputs to `float32` and L2-normalizes them to exact unit norm (`1.000000`), matching `packages/models/embeddings/base.py`. All 6 compatibility checks exceeded `0.99979` cosine similarity; tiny differences (`<= 0.003` max abs diff) are expected CPU/GPU and `bf16`/`fp16`/`fp32` rounding differences.

---

## 5. Retrieval Design & Workflow Integration Boundary

- **Patent-level retrieval (`all_elements` / `title_all_elements`):**
  - Formats the approved Unsur list via `format_patent_query_text(...)` reusing `dedupe_elements_preserve_order()` and `PATENT_REPRESENTATION_REGISTRY` — **never includes generated `Tanım` definitions**.
  - For Qwen3, sends `DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION`; for EmbeddingGemma-2, sends `task: search result | query: ...`; for PatentSBERTa, sends symmetric formatted text.
  - Queries `patent_embeddings` with parameterized Exact KNN (`<=>`), deterministic tie-breaking (`cosine_distance ASC, p.id ASC`), optional `patent_ids` / `exclude_patent_ids`, returning one row per distinct patent.
- **Element-level retrieval (`name_only`):**
  - Formats a single approved Unsur via `format_element_query_text(...)` and refuses combined definition representations (`name_definition`, `full_context`, etc.) for name-only queries.
  - Supports global search and patent-filtered search (`patent_ids`).
  - Defaults to `deduplicate_by_element=True` (`DISTINCT ON (pe.id)` ranked by minimum cosine distance) and attaches all existing `element_definitions` rows and provenance metadata.
- **Phase 2 LangGraph HITL boundary:**
  - `extract_approved_element_names(workflow_state)` strictly requires `review_status == "approved"` and non-empty `approved_elements`. It raises `ValueError` for `pending`, `revise_requested`, `cancelled`, or missing review states.
  - `retrieve_for_approved_workflow(...)` feeds approved elements into `SemanticRetrievalService.retrieve_similar_patents(...)` without altering the Phase 2 LangGraph topology.

---

## 6. Environment Configuration & CLI Commands

Add to local `.env` (never commit `.env`):

```env
EMBEDDING_PROVIDER=remote_http
EMBEDDING_API_BASE_URL=https://<your-active-tunnel>.trycloudflare.com
EMBEDDING_API_KEY=
EMBEDDING_TIMEOUT_SECONDS=60.0
EMBEDDING_MAX_RETRIES=2
EMBEDDING_DEFAULT_MODEL=qwen3-embedding-0.6b-hf-fp16
```

### Example Commands

```powershell
# Health check & registry compatibility
.venv\Scripts\python.exe -m packages.rag.retrieval --health-check

# Stored-vector compatibility check (all 3 models)
.venv\Scripts\python.exe -m packages.rag.retrieval --check-compatibility --scope patent --representation all_elements --all-models --sample-size 3
.venv\Scripts\python.exe -m packages.rag.retrieval --check-compatibility --scope definition --representation name_only --all-models --sample-size 3

# Patent-level retrieval (prompt example list across all 3 models)
.venv\Scripts\python.exe -m packages.rag.retrieval --mode patent `
  --elements "Gövde, Bağlantı elemanı, Destek elemanı, Ayar mekanizması, Tutucu" `
  --all-models --top-k 5

# Patent-level retrieval from a Phase 2 dev fixture (explicitly labeled non-human-approved)
.venv\Scripts\python.exe -m packages.rag.retrieval --mode patent `
  --elements-file evaluations/unsur_extraction/phase_2_4/multimodal_v2/P0485/ai_elements.json `
  --fixture-label "phase_2_4_P0485_ai_candidates_not_human_approved" `
  --all-models --top-k 5

# Element-level retrieval (global & patent-filtered)
.venv\Scripts\python.exe -m packages.rag.retrieval --mode element --element "Bağlantı elemanı" --all-models --top-k 5
.venv\Scripts\python.exe -m packages.rag.retrieval --mode element --element "Bağlantı elemanı" --patent-ids 74,264,137 --all-models --top-k 5
```

---

## 7. Live Integration Test Results & Latencies

Saved locally (gitignored) under `evaluations/retrieval/phase_3_1/`.

> **Note:** Similarity scores are `cosine_similarity = 1.0 - cosine_distance`, **not calibrated probabilities**, and raw scores from different models must not be compared or combined directly. No Precision@K / Recall@K / MRR / nDCG claims are made in Phase 3.1.

### A. Self-Retrieval Sanity Check (`P0024` stored `all_elements`, `patent_id=2`)

| Model Key | Rank #1 | Sim | Embed (s) | DB (ms) | E2E (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen3-embedding-0.6b-hf-fp16` | `P0024` (`id=2`) **HIT** | `0.804864` | `9.020` | `126.3` | `9.146` |
| `patentsberta-fp16` | `P0024` (`id=2`) **HIT** | `0.999999` | `0.801` | `48.9` | `0.850` |
| `embeddinggemma-2-hf-fp32` | `P0024` (`id=2`) **HIT** | `0.963713` | `3.145` | `76.2` | `3.221` |

*(Asymmetric query instructions on Qwen3 and EmbeddingGemma-2 naturally produce self-similarity `< 1.0` against raw document vectors, whereas symmetric PatentSBERTa yields `0.999999`.)*

### B. Patent-Level Retrieval — Prompt Example Unsur List
Query: `Unsurlar: Gövde, Bağlantı elemanı, Destek elemanı, Ayar mekanizması, Tutucu`

| Model Key | Top-3 Patents (`cosine_similarity`) | Embed (s) | DB (ms) | E2E (s) |
| --- | --- | ---: | ---: | ---: |
| `qwen3-embedding-0.6b-hf-fp16` | `#1 P0538` mühimmat titreşim test düzeneği (`0.615038`), `#2 P0056` eklemeli imalat cihazı (`0.600458`), `#3 P0159` hava aracı (`0.589411`) | `9.806` | `621.8` | `10.428` |
| `patentsberta-fp16` | `#1 P0365` fırlatıcı mekanizması (`0.904728`), `#2 P0471` sabitleme sistemi (`0.889460`), `#3 P0485` kelepçe düzeneği (`0.884894`) | `0.563` | `80.3` | `0.643` |
| `embeddinggemma-2-hf-fp32` | `#1 P0481` test düzeneği (`0.862820`), `#2 P0365` fırlatıcı mekanizması (`0.856959`), `#3 P0060` yük sabitleme sistemi (`0.855905`) | `1.483` | `63.5` | `1.546` |

### C. Patent-Level Retrieval — Phase 2 Dev Fixture (`P0485` AI candidates, *not human-approved*)
Query: 13 elements from `evaluations/unsur_extraction/phase_2_4/multimodal_v2/P0485/ai_elements.json` (hydraulic pipe clamp holder).

| Model Key | Top-3 Patents (`cosine_similarity`) | Embed (s) | DB (ms) | E2E (s) |
| --- | --- | ---: | ---: | ---: |
| `qwen3-embedding-0.6b-hf-fp16` | `#1 P0201` iletim sistemi (`0.531300`), `#2 P0690` akışkan iletim mekanizması (`0.514016`), `#3 P0357` kapı kilit mekanizması (`0.497471`) | `33.867` | `597.4` | `34.464` |
| `patentsberta-fp16` | `#1 P0262` ayarlanabilir ekipman montaj sistemi (`0.925451`), `#2 P0503` Kanopi Kilit Mekanizması (`0.917408`), `#3 P0513` kapak hareket mekanizması (`0.914814`) | `0.910` | `70.1` | `0.980` |
| `embeddinggemma-2-hf-fp32` | `#1 P0690` akışkan iletim mekanizması (`0.812222`), `#2 P0262` ayarlanabilir ekipman montaj sistemi (`0.789648`), `#3 P0389` sabitleyici (`0.788733`) | `3.972` | `58.0` | `4.030` |

### D. Element-Level Retrieval (`name_only`, global & patent-filtered)
- **`"Bağlantı elemanı"` (global, Top-3):** All 3 models retrieved exact-match `bağlantı elemanı` elements across distinct patents (`P0024`, `P0049`, `P0067` with deterministic tie-break `element_id ASC`: Qwen3 `0.693079`, PatentSBERTa `0.999999`, EmbeddingGemma-2 `0.949516`).
- **`"Basınç tahliye valfi"` (global, Top-3):**
  - Qwen3 (`3.513s` embed / `744.7ms` DB): `basınç ölçer@4197` (`0.578912`), `basınç duvarı@P0371` (`0.536313`), `hidrürleme haznesi çıkış valfi@P0152` (`0.533730`).
  - PatentSBERTa (`0.493s` embed / `264.8ms` DB): `elek çıkış valfi@P0152` (`0.881486`), `tahliye kapısı@P0541` (`0.875265`), `başlık@P0053` (`0.861074`).
  - EmbeddingGemma-2 (`1.036s` embed / `240.2ms` DB): `elek çıkış valfi@P0152` (`0.890532`), `basınç mekanizması@P0838` (`0.886013`), `birinci hazne çıkış valfi@P0152` (`0.881966`).
- **`"Bağlantı elemanı"` (filtered `--patent-ids 74,264,137`):** All 3 models strictly restricted results to `P0201`, `P0690`, and `P0357`, retrieving `ikinci bağlantı elemanı`, `birinci bağlantı elemanı`, `dördüncü bağlantı elemanı`, `bağlayıcı`, `bağlantı rodu`, and `konektör ara parçası` (DB latency `51.9–73.7ms`).

### E. Failure Handling Verification (`6/6 PASSED`)
| Test Case | Result | Raised Exception |
| --- | --- | --- |
| Invalid URL (`"not-a-url"`) | PASS | `ValueError` |
| Colab notebook URL (`colab.research.google.com/drive/...`) | PASS | `ValueError` |
| Unreachable runtime (`http://127.0.0.1:59999`) | PASS | `EmbeddingTimeoutError` |
| Short timeout (`0.001s`) | PASS | `EmbeddingTimeoutError` |
| Unsupported DB model (`qwen3-embedding-0.6b` Ollama) | PASS | `EmbeddingModelUnavailableError` |
| Missing DB representation (`nonexistent_rep`) | PASS | `KeyError` |

*(Additional mocked unit tests cover `404` no-retry + secret redaction, transient `URLError` retry, `EmbeddingConnectionError`, wrong dimensions, `NaN`, silent model substitution, and unapproved workflow state rejection.)*

---

## 8. Limitations, Confidentiality & Phase 3.2 Recommendations

- **Ephemeral Colab CPU runtime:** The tunnel URL changes whenever Colab restarts; update `EMBEDDING_API_BASE_URL` in `.env`. On CPU, Qwen3-Embedding-0.6B takes ~3.5–34s per query; switching Colab to **T4/L4 GPU** (or a dedicated server / ngrok static domain) will reduce latency sharply.
- **Confidentiality:** Queries sent over `EMBEDDING_API_BASE_URL` leave the local machine. Always confirm authorization before sending confidential patent inputs to an external tunnel, and configure `EMBEDDING_API_KEY` on both server and client for authenticated HTTPS access.
- **Phase 3.2 recommendations:**
  1. Build a formal expert-annotated Turkish retrieval benchmark (patent-level and element-level relevance judgments) to compute validated Recall@K, MRR, and nDCG across all 3 models.
  2. Test `title_all_elements` vs `all_elements` and `name_definition` / `full_context` representations once benchmark annotations exist.
  3. Consider switching Colab to GPU (or self-hosted GPU inference) before running large batch evaluations or adding BM25 / hybrid RRF / reranking.
