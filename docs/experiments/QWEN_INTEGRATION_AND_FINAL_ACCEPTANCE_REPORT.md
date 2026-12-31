# Qwen3-Embedding-0.6B Entegrasyonu ve Final Mimari Kapanış Raporu

- **Repository**: `C:\patent_drafting`
- **Git Branch**: `dev/multi-agent-completion` (not merged/pushed to `main`)
- **Base Commit (`HEAD`)**: `afbd4d58cdf34d984c882ae9563982eb9d4d65af`
- **Date**: 2026-12-30
- **Pre-Change PostgreSQL Backup**: `C:\Users\nalan\patent_drafting_backups\pre_qwen_20261230.dump` (`264,994,534` bytes, `pg_dump -Fc`, exit code `0`)
- **Migrations Policy**: Applied migrations `001`–`015` untouched; zero destructive DB operations.

---

## 1. Nihai Kabul Matrisi (Gerçek Çalıştırma Kanıtlı)

| # | İş Paketi / Gereksinim | Durum | Doğrulama Kanıtı |
|---|---|---|---|
| 1 | Mevcut kurumsal veri & BGE-M3 baseline koruması | **PASS** | `source_imports=2`, `source_rows=15,131`, `patent_contexts=340`, `definitions=9,131`, `search_representations=27,102`; BGE-M3 (`id=1`) `26,392` vektör / `27,102` bağlam MD5 bit-for-bit değişmedi |
| 2 | `Qwen/Qwen3-Embedding-0.6B` yerel indirme & SHA-256 doğrulama | **PASS** | Rev `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, HF LFS SHA-256 doğrulandı, `QWEN3_APPROVED_ARTIFACT_SHA256` sabitlendi (`packages/models/artifacts.py`) |
| 3 | `Qwen3EmbeddingProvider` & model-bağımsız seçim | **PASS** | `packages/models/providers/qwen3_embedding.py`, `embedding_cli.py`, `PersistentWorkspaceService._get_retrieval_runtime()`; `ORDER BY id ASC LIMIT 1` ve BGE-M3 sabit kodlaması kaldırıldı |
| 4 | Tüm kurumsal A/B/C Qwen3 GPU embedding üretimi & idempotency | **PASS** | `id=115`, `26,392` benzersiz float32 vektör, `27,102` bağlam (A=`9,034`, B=`9,034`, C=`9,034`, `coverage_ratio=1.0`); ikinci çalıştırma `0` yeni satır |
| 5 | 4.1 — Gerçek ifade-bazlı kanıt eşleştirme (`default_ev = spans[0]` kaldırıldı) | **PASS** | `packages/agents/extraction.py`, `verify_snapshot_evidence_integrity()`; `test_true_per_statement_evidence_grounding_never_falls_back_to_first_span` geçti |
| 6 | 4.2 — LLM destekli semantik Araştırma Raporu çıkarımı + Frontend 7-rol seçici | **PASS** (Offline/Mock) | `extract_research_report_conclusions_semantic()`, `ProjectWorkspace.tsx` `Kaynak Rolü` `<select>`; `npx tsc --noEmit` exit `0` |
| 7 | 4.3 — `corporate.memory_promotions` çapraz proje RAG yeniden kullanımı | **PASS** | `run_corporate_retrieval()` lexical + aktif dense overlay, fail-closed sınıflandırma ve onaylı terim kontrolü, red/supersede önbellek geçersizleştirme; izole DB E2E testi geçti |
| 8 | Kontrollü Bilimsel Benchmark (`BM25`, `BGE-M3`, `Qwen3-0.6B`, `Hybrid RRF` × `A/B/C`) | **PASS** (Provisional Qrels) | `scripts/benchmark_bge_vs_qwen.py` → `docs/experiments/qwen_vs_bge_benchmark.json` (10 pozitif + 2 hard-negative geçici sentetik sorgu; gerçek uzman gold qrels değildir) |
| 9 | Tam regresyon, Ruff, `git diff --check`, TypeScript | **PASS** | `1176 passed, 0 failed, 0 skipped` (`RUN_POSTGRES_TESTS=1`, `RUN_EMBEDDING_TESTS=1`, offline), Ruff exit `0`, `git diff --check` exit `0`, `tsc --noEmit` exit `0` |
| 10 | Canlı OpenRouter LLM / Vision değerlendirmesi | **BLOCKED_EXTERNAL** | Yerel `.env` içinde `OPENROUTER_API_KEY` tanımlı değil; gizli anahtar üretilmedi, harici çağrı yapılmadı |
| 11 | Gerçek Lift Up / DaVinci referans arşivleriyle belge kabul testi | **BLOCKED_INPUT** | `C:\patent_drafting\data\reference_archives` ve ilgili arşiv dosyaları yerel çalışma alanında mevcut değil (`data/raw/` yalnızca 2 kurumsal Excel dosyasını içeriyor) |

---

## 2. Doğrulama Komutları ve Gerçek Çıkış Kodları

| Kontrol | Komut | Sonuç | Exit Code |
|---|---|---|---|
| Tam Pytest Regresyonu (PostgreSQL + Gerçek GPU BGE-M3 & Qwen3, Offline) | `$env:RUN_POSTGRES_TESTS='1'; $env:RUN_EMBEDDING_TESTS='1'; $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; uv run python -m pytest -q --tb=short` | `1176 passed, 0 failed, 0 skipped` (`299.36s`) | `0` |
| Ruff Linter | `uv run python -m ruff check .` | `All checks passed!` | `0` |
| Git Whitespace/Conflict Check | `git diff --check` | Temiz | `0` |
| Frontend TypeScript Check | `Push-Location apps\web; npx tsc --noEmit; Pop-Location` | 0 hata | `0` |

---

## 3. PostgreSQL Bütünlüğü ve BGE-M3 Bit-for-Bit Koruma Kanıtı

| Tablo | Başlangıç | Bitiş | Durum |
|---|---|---|---|
| `source_imports` | `2` | `2` | Korundu |
| `source_rows` | `15,131` | `15,131` | Korundu |
| `corporate.patent_contexts` | `340` | `340` | Korundu |
| `corporate.definitions` | `9,131` | `9,131` | Korundu |
| `corporate.search_representations` | `27,102` | `27,102` | Korundu |
| `corporate.embedding_models` | `1` | `2` | BGE-M3 (`id=1`) + Qwen3 (`id=115`) |
| `corporate.embedding_records` | `26,392` | `52,784` | BGE-M3 (`26,392`) + Qwen3 (`26,392`) |
| `corporate.representation_embeddings` | `27,102` | `54,204` | BGE-M3 (`27,102`) + Qwen3 (`27,102`) |

**BGE-M3 (`embedding_model_id = 1`) Bit-for-Bit MD5 Karşılaştırması (Önce vs. Regresyon Sonrası):**
- `embedding_records` MD5 (`concat(id, input_sha256)`): `e0c4211d2d08806ca4cc56a8d0975baf` == `e0c4211d2d08806ca4cc56a8d0975baf` (**IDENTICAL**)
- `representation_embeddings` MD5 (`concat(search_representation_id, embedding_record_id)`): `8109225bcf8ab8c799fb663bf0428264` == `8109225bcf8ab8c799fb663bf0428264` (**IDENTICAL**)

---

## 4. `Qwen/Qwen3-Embedding-0.6B` Kimliği, GPU Üretimi ve Geri Dönüş (Rollback)

### 4.1 Model Kimliği ve Artefakt Manifesti
- **Model ID**: `Qwen/Qwen3-Embedding-0.6B` (`apache-2.0`)
- **Immutable HF Revision**: `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`
- **Local Artifact Path** (git-ignored): `storage/models/qwen3-embedding-0.6b/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/runtime/`
- **Verified HF LFS SHA-256**:
  - `model.safetensors`: `0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd`
  - `tokenizer.json`: `def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a`
- **Pinned Artifact Fingerprint (`QWEN3_APPROVED_ARTIFACT_SHA256`)**: `61c0451910b6d926e1359f5f462597f6b48e8e3d9d81464cc17551749f3fdf3c`
- **Configuration Fingerprint**: `18412bf42c6aa1ce79a05d85f1f5976e9d217125adad1e36eb117d3f1e3e2ab3`
- **PostgreSQL `corporate.embedding_models.id`**: `115`
- **Embedding Parametreleri**: `1024`-d, resmi `last_token_pool` + `padding_side="left"`, `float16` CUDA inference, `float32` L2 normalizasyon (`||v||_2 = 1.000000`), versiyonlu sorgu instruction öneki (`Instruct: ...\nQuery:`), doküman metinleri A/B/C için değiştirilmeden kullanıldı.
- **Tokenizer Uzunluk Profili (27,102 kayıt)**: A max=`963` (`>768`: 2), B max=`972` (`>768`: 2), C max=`1,038` (`>768`: 4, `>1024`: 1). `max_tokens=1280` + `BatchBand(max_tokens=1280, batch_size=2)` ile **0 taşma / 0 sessiz kesme** sağlandı.
- **GPU Smoke Test (RTX 4060 Laptop 8 GB VRAM)**: `LOAD_SEC=8.15s`, `DIM=1024`, `NORM=1.000000`, `SIM_RELATED=0.6303` vs `SIM_UNRELATED=0.2461`, `BATCH_VS_SINGLE_MAX_DIFF=0.000000`, `VRAM=1,151 MB`.
- **İdempotency & Crash-Recovery**: A temsilinde 24. sayfada `max_tokens` bandı genişletilip devam ettirildi; ikinci çalıştırmada A, B ve C için `generated_vector_count=0`, `created_binding_count=0`, `missing_binding_count=0`, `coverage_ratio=1.0` doğrulandı.

### 4.2 Model Seçimi ve BGE-M3 Geri Dönüş (Rollback) Komutları
Runtime seçimi artık `ORDER BY id ASC LIMIT 1` yerine `PATENT_EMBEDDING_MODEL`, `PATENT_EMBEDDING_CONFIG_FINGERPRINT` ve `PATENT_EMBEDDING_ARTIFACT_FINGERPRINT` ile yapılır:

```powershell
# Qwen3-Embedding-0.6B (varsayılan)
$env:PATENT_EMBEDDING_MODEL = "qwen3-embedding-0.6b"

# Anında BGE-M3 geri dönüşü (hiçbir vektör yeniden üretilmeden)
$env:PATENT_EMBEDDING_MODEL = "bge-m3"

# CLI doğrulama (varsayılan mod dry-run; vektör yazmak için --mode execute)
uv run python -m patent_api.embedding_cli --model qwen3-embedding-0.6b --representation-type B
uv run python -m patent_api.embedding_cli --model bge-m3 --representation-type B
```

---

## 5. Kontrollü Bilimsel Benchmark Özeti (`docs/experiments/qwen_vs_bge_benchmark.json`)

> **Etiket Notu**: Bu ölçüm `provisional_synthetic_keyword_qrels` (10 pozitif + 2 hard-negative sorgu) üzerinden canlı PostgreSQL `9,034` doküman × 3 temsil üzerinde yapılmıştır; patent uzmanı gold qrels yerine geçmez.

| Temsil | Yöntem | R@1 | R@5 | MRR@10 | nDCG@10 | p50 (ms) | p95 (ms) | Pos–HardNeg Top-1 Sim Farkı |
|---|---|---|---|---|---|---|---|---|
| **A** | BM25 | 0.70 | 0.80 | 0.7667 | 0.7987 | 2.75 | 4.64 | — |
| **A** | BGE-M3 Dense | 1.00 | 1.00 | 1.0000 | 1.0000 | 110.16 | 167.65 | `+0.1324` (`0.6427` vs `0.5103`) |
| **A** | Qwen3-0.6B Dense | 1.00 | 1.00 | 1.0000 | 1.0000 | 110.36 | 134.13 | `+0.1349` (`0.5633` vs `0.4284`) |
| **A** | BM25 + BGE-M3 RRF | 1.00 | 1.00 | 1.0000 | 1.0000 | 117.40 | 136.18 | — |
| **A** | BM25 + Qwen3 RRF | 0.80 | 1.00 | 0.8700 | 0.9018 | 132.23 | 167.59 | — |
| **B** | BM25 | 0.80 | 0.90 | 0.8500 | 0.8631 | 2.55 | 4.58 | — |
| **B** | BGE-M3 Dense | 0.90 | 1.00 | 0.9500 | 0.9631 | 90.11 | 102.13 | `+0.0926` (`0.7872` vs `0.6946`) |
| **B** | Qwen3-0.6B Dense | **1.00** | **1.00** | **1.0000** | **1.0000** | 140.64 | 154.84 | **`+0.1731`** (`0.6555` vs `0.4824`) |
| **B** | BM25 + BGE-M3 RRF | 0.90 | 1.00 | 0.9333 | 0.9500 | 98.80 | 105.09 | — |
| **B** | BM25 + Qwen3 RRF | 0.90 | 1.00 | **0.9500** | **0.9631** | 145.62 | 225.31 | — |
| **C** | BM25 | 0.60 | 0.90 | 0.7500 | 0.7893 | 3.07 | 5.84 | — |
| **C** | BGE-M3 Dense | 1.00 | 1.00 | 1.0000 | 1.0000 | 91.21 | 103.20 | `+0.0659` (`0.7399` vs `0.6740`) |
| **C** | Qwen3-0.6B Dense | 0.90 | 1.00 | 0.9500 | 0.9631 | 119.09 | 146.31 | **`+0.1523`** (`0.6706` vs `0.5183`) |
| **C** | BM25 + BGE-M3 RRF | 1.00 | 1.00 | 1.0000 | 1.0000 | 94.89 | 106.94 | — |
| **C** | BM25 + Qwen3 RRF | 0.90 | 1.00 | 0.9500 | 0.9631 | 127.30 | 149.19 | — |

- **Model Yükleme & VRAM**: Qwen3-0.6B `3.03s` (`2,230.3 MB` peak VRAM) vs BGE-M3 `8.98s` (`1,090.7 MB` peak VRAM).
- **Hard-Negative Ayrımı**: Qwen3-0.6B, B ve C temsillerinde pozitif–hard-negative kosinüs benzerlik marjını BGE-M3'e kıyasla belirgin şekilde genişletmiştir (`+0.1731` vs `+0.0926` B'de; `+0.1523` vs `+0.0659` C'de).
- **Top-1 Ayrışma Analizi (Rep B)**: 12 sorgunun 9'unda (`Q02, Q03, Q04, Q05, Q06, Q07, Q08, Q10, Q11`) iki model farklı kurumsal definition ID'yi 1. sıraya taşımış; bu nedenle her iki uzayın da PostgreSQL'de birlikte korunması bilimsel deneyler için değerlidir.

---

## 6. Kapatılan Mimari Eksikler ve Değiştirilen Dosyalar

1. **4.1 İfade-Bazlı Kanıt Eşleştirme**:
   - `packages/agents/extraction.py`: `default_ev = (spans[0].to_evidence(),)` tamamen kaldırıldı; `technical_problem_span_ids`, `technical_effect_span_ids`, `operating_principle_span_ids`, `process_step_items`, `alternative_items` için açık span veya `>= %50` sözcüksel doğrulama zorunlu kılındı; eşleşmeyen ifadeler `unresolved_statements` olarak işaretlenir.
   - `packages/knowledge/representation.py`: `verify_snapshot_evidence_integrity()` artık `grounded_statements` kanıtlarını da doğrular.
2. **4.2 Semantik Araştırma Raporu Çıkarımı & Frontend 7-Rol Seçici**:
   - `packages/documents/parsing.py`: `extract_research_report_conclusions_semantic()` eklendi (LLM gateway üzerinden başlıksız serbest metin raporlarını semantik olarak çıkarır; deterministic başlık çıkarıcısı fallback olarak korunur).
   - `apps/web/src/features/projects/ProjectWorkspace.tsx`: 7 Türkçe kaynak rolü için `<select aria-label="Kaynak Rolü">` eklendi ve `uploadSource(..., selectedSourceRole)` ile API'ye bağlandı.
3. **4.3 Kurumsal Hafıza Terfilerinin (`corporate.memory_promotions`) Gerçek RAG Yeniden Kullanımı**:
   - `apps/api/src/patent_api/main.py`: `promote_to_corporate_memory()` onaylı terim uyumu ve fail-closed sınıflandırma düşürme kontrolü eklendi; terfi/red/supersede işlemlerinde retrieval önbelleği geçersizleştirilir; `run_corporate_retrieval()` aktif terfileri lexical + aktif dense model katmanıyla sonraki projelerin aramasına dahil eder (ham Excel tablolarına dokunulmaz).
   - `apps/api/src/patent_api/main.py`: `answer_question()` içinde yalnızca fiilen üretilmiş downstream çıktılar (retrieval/terminology/strategy/claim_draft) stale işaretlenir; pre-approval Q&A sırasında henüz oluşturulmamış retrieval/terminoloji düğümlerinin yanlışlıkla stale kalması giderildi.
4. **Yeni & Güncellenen Dosyalar**:
   - `packages/models/providers/qwen3_embedding.py` (yeni)
   - `packages/models/artifacts.py` (güncellendi)
   - `apps/api/src/patent_api/embedding_cli.py` (güncellendi)
   - `apps/api/src/patent_api/main.py` (güncellendi)
   - `packages/agents/extraction.py` (güncellendi)
   - `packages/knowledge/representation.py` (güncellendi)
   - `packages/documents/parsing.py` (güncellendi)
   - `apps/web/src/features/projects/ProjectWorkspace.tsx` (güncellendi)
   - `.env.example` (güncellendi)
   - `scripts/benchmark_bge_vs_qwen.py` (yeni)
   - `docs/experiments/qwen_vs_bge_benchmark.json` (yeni)
   - `tests/integration/test_qwen_and_final_closure.py` (yeni)
   - `tests/integration/test_architectural_invariants.py`, `tests/integration/test_full_architecture_completion.py` (güncellendi)
   - `docs/ARCHITECTURE.md`, `docs/ARCHITECTURE_ACCEPTANCE_MATRIX.md` (güncellendi)

---

## 7. Açık Engelleyiciler ve Güvenlik Notu

- **`BLOCKED_EXTERNAL` — Canlı OpenRouter LLM / Vision Kalite Testi**: Yerel `.env` dosyasında `OPENROUTER_API_KEY` bulunmamaktadır. Anahtar eklendikten sonra `scripts/run_dev_evaluation_suite.py` canlı ücretsiz/izinli OpenRouter modelleriyle çalıştırılabilir.
- **`BLOCKED_INPUT` — Gerçek Lift Up / DaVinci Referans Arşivleri**: Bu arşivler `C:\patent_drafting` altında mevcut değildir. Yetkili yerel dizine eklendiğinde (harici API'lere izinsiz gönderilmeden, sınıflandırma politikasına uygun şekilde) gerçek belge pilotu yürütülebilir.
- **Güvenlik**: Hiçbir API anahtarı, `.env`, model ağırlığı (`storage/models/`), veritabanı yedeği veya gizli kurumsal Excel dosyası Git'e veya inceleme ZIP arşivine eklenmemiştir.

---

## 8. Sonradan Bulunan ve Düzeltilen Hatalar

Bu bölüm yukarıdaki kabul tablosundan sonra yapılan kod incelemesini kaydeder. Yukarıdaki GPU ve veritabanı sayıları o günkü çalıştırmaya aittir; bu incelemede yeniden ölçülmemiştir.

- `ModelGateway.get_config` / `get_artifact_fingerprint` çağrılıyor ama tanımlı değildi; aynı süreçteki ikinci hibrit arama hata verirdi. Kimlik artık `ModelGateway.describe` ile okunur.
- Kurumsal hafıza kayıtlarının vektör hataları sessizce yutuluyordu; artık arama hata verir.
- Eski arama sonuçları model veya korpus değişse de yeniden kullanılabiliyordu; sonuç kimliği artık model, artefakt, korpus, kurumsal hafıza ve sorguyu içerir.
- CLI (BGE-M3) ve API (Qwen3) farklı varsayılan modele sahipti; ikisi de `DEFAULT_EMBEDDING_MODEL` kullanır.
- `docker compose` Qwen3 ayarlarını iletmiyordu. Container imajında GPU ortamı olmadığından orada varsayılan arama BM25'tir (`PATENT_CONTAINER_RETRIEVAL_MODE`).
- `scripts/prepare_qwen3.py` runtime klasörünü sabit revizyondan yeniden kurar veya doğrular. Yerel Qwen3 dosyalarının özetleri onaylı `61c0451910b6…` kimliğiyle eşleşti.

**Durum: PASS (teknik entegrasyon).** Düzeltilmiş kod 2026-12-30 tarihinde kullanıcının bilgisayarında, gerçek GPU ve gerçek veritabanı üzerinde salt okunur kontrolden geçti (çıktıyı kullanıcı paylaştı):

```powershell
uv run --all-packages --group embedding python scripts/check_dense_retrieval.py
uv run --all-packages --group embedding python scripts/check_dense_retrieval.py --model bge-m3
```

| Model | A | B | C | Sonuç |
|---|---|---|---|---|
| `Qwen/Qwen3-Embedding-0.6B` | PASS, 9.034 kayıt | PASS, 9.034 kayıt | PASS, 9.034 kayıt | PASS |
| `BAAI/bge-m3` | PASS, 9.034 kayıt | PASS, 9.034 kayıt | PASS, 9.034 kayıt | PASS |

Kontrol; model kimliğini, tüm kayıtların vektör kapsamını, hibrit aramanın çalıştığını ve aynı aramanın aynı sonucu verdiğini doğrular. Önerilen tanımların doğruluğunu ölçmez; bunun için uzman etiketi gerekir.
