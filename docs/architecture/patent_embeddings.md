# ARIES Phase 1 — Patent-Level Embedding Architecture

Simplified unified embedding pipeline supporting both `definition` and `patent` scopes with the existing `patent_rag_embeddings_v1` bundle format (`manifest.json`, `records.jsonl`, `vectors.f32`).

## Architecture

- **Database schema**: [001_add_patent_embeddings.sql](file:///c:/Users/anisa/patent_drafting/deploy/postgres/migrations/001_add_patent_embeddings.sql) (synced with [schema.sql](file:///c:/Users/anisa/patent_drafting/deploy/postgres/schema.sql)).
  - `embedding_representations.scope`: `'definition' | 'patent'` (default `'definition'`).
  - `patent_embeddings`: `patent_id` (`ON DELETE CASCADE`), `model_id`, `representation_id`, `embedded_text`, `source_hash`, `embedding` (untyped `VECTOR`, Exact KNN), `created_at`, `updated_at`, `UNIQUE (patent_id, model_id, representation_id)`.
  - Triggers: `trg_validate_patent_embedding_dimensions` (reuses `validate_embedding_dimensions()`) and `trg_validate_patent_embedding_scope` (enforces `scope = 'patent'`).
  - Existing `definition_embeddings` (`137,760` rows) remain untouched.
- **Shared DB-free core**: [embedding_bundle.py](file:///c:/Users/anisa/patent_drafting/packages/rag/ingestion/embedding_bundle.py) — reused identically by local CLI and Google Colab (`patent_embed_runtime.zip`). Kept separate from `embedding_generator.py` only so Colab never imports PostgreSQL/`psycopg`.
- **Unified local pipeline**: [embedding_generator.py](file:///c:/Users/anisa/patent_drafting/packages/rag/ingestion/embedding_generator.py) — handles `--scope definition` (default) and `--scope patent`.
- **Representations**: [text_builder.py](file:///c:/Users/anisa/patent_drafting/packages/rag/ingestion/text_builder.py) — `all_elements` v1 (`Unsurlar: {all_elements}`) and `title_all_elements` v1 (`Başlık: {title}\nUnsurlar: {all_elements}`), using NFC normalization, whitespace cleanup, Turkish-aware deduplication, original casing, and original element order.
- **Exact KNN smoke test**: [semantic.py](file:///c:/Users/anisa/patent_drafting/packages/rag/search/semantic.py).

## Variant A Target Models (`352 × 2 × 3 = 2,112` vectors)

| Model Key | DB `id` | HF Model | Quant | Dims | Max Tokens |
| --- | ---: | --- | --- | ---: | ---: |
| `qwen3-embedding-0.6b-hf-fp16` | `7` | `Qwen/Qwen3-Embedding-0.6B` | `fp16` | `1024` | `32768` |
| `patentsberta-fp16` | `9` | `AI-Growth-Lab/PatentSBERTa` | `fp16` | `768` | `512` |
| `embeddinggemma-2-hf-fp32` | `10` | `google/embeddinggemma-2` | `fp32` | `768` | `2048` |

## Commands

### 1. Export Patent Texts + Colab Runtime Package
```powershell
.venv\Scripts\python.exe -m packages.rag.ingestion.embedding_generator `
    --scope patent `
    --export-texts data/processed/patent_texts_2reps.jsonl.gz `
    --runtime-zip data/processed/patent_embed_runtime.zip
```

### 2. Generate Embeddings (Colab GPU or Local)
- **Colab**: open [colab_generate_patent_embeddings.ipynb](file:///c:/Users/anisa/patent_drafting/notebooks/colab_generate_patent_embeddings.ipynb) (T4/L4 GPU), set `HF_TOKEN` in Colab Secrets, upload `patent_embed_runtime.zip` and `patent_texts_2reps.jsonl.gz`, and download the 3 `<model_key>_patent_embeddings.zip` bundles.
- **Local**:
```powershell
.venv\Scripts\python.exe -m packages.rag.ingestion.embedding_generator `
    --scope patent `
    --generate-bundle data/processed/patent_texts_2reps.jsonl.gz `
    --output-bundle data/processed
```

### 3. Import & Verify (Local PostgreSQL)
```powershell
.venv\Scripts\python.exe -m packages.rag.ingestion.embedding_generator `
    --import-embeddings `
    "data/processed/qwen3-embedding-0.6b-hf-fp16_patent_embeddings.zip" `
    "data/processed/patentsberta-fp16_patent_embeddings.zip" `
    "data/processed/embeddinggemma-2-hf-fp32_patent_embeddings.zip"

.venv\Scripts\python.exe -m packages.rag.ingestion.embedding_generator --verify
```

### 4. Exact KNN Smoke Test
```powershell
.venv\Scripts\python.exe -m packages.rag.search.semantic `
    --model patentsberta-fp16 `
    --representation all_elements `
    --patent-file "<patents.file_name>" `
    --top-k 5
```

> **Note**: `P0501` (66 elements, ~1,330 chars) may exceed `PatentSBERTa`'s `512`-token cap. The pipeline warns and records exact token counts in `manifest.json` without dropping any patent.
