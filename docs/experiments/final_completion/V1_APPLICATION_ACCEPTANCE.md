# V1 Application Acceptance Report — Patent Drafting System (TUSAŞ Lift-Up)

- **Repository**: `C:\patent_drafting`
- **Branch**: `nalan`
- **Date**: 2026-12-29
- **Acceptance Status**: **ACCEPTED (All 24 real-browser E2E steps, real 9,034-doc BM25 + BGE-M3 hybrid retrieval, module-level ungrounded feature blocking, process restart, selective recompute, and full 1,128-test regression passed)**

---

## 1. Tamamlanan Değişiklikler ve Dosyalar

| Alan | Dosya | Yapılan Değişiklik |
|---|---|---|
| Container & Konfigürasyon | `apps/api/src/patent_api/config.py` | `load_database_settings(..., allow_missing_env_file=True)` eklendi; `.env` dosyası olmayan container ortamlarında ortam değişkenlerinden kesintisiz okuma sağlandı (eksik explicit dosya testi korundu). |
| Dağıtım & Kalıcılık | `deploy/compose.yaml` | `api` ve `worker` servislerine `patent_project_storage` kalıcı volume'ü, salt-okunur `../storage/models:/app/storage/models:ro` mount'ı ve `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` / `PATENT_STORAGE_ROOT` ayarları eklendi. `patent_pgdata` korundu. |
| Tek Komut Başlatma / Durdurma | `scripts/start_app.ps1`, `scripts/stop_app.ps1` | Windows üzerinde Docker PostgreSQL + `python -m uvicorn` (GPU BGE-M3) + `patent_api.worker_cli` + Next.js production sunucusunu tek komutla başlatıp güvenli biçimde durduran PowerShell scriptleri oluşturuldu (`uvicorn.exe` Windows App Control engeli `python -m uvicorn` ile çözüldü). |
| Dokümantasyon | `README.md` | Gerçek tek-komut Windows çalıştırma, durdurma, URL'ler ve Docker Compose `app` profili talimatları güncellendi. |
| Gerçek Hybrid Retrieval | `apps/api/src/patent_api/main.py`, `packages/drafting/terminology.py` | `run_corporate_retrieval()` gerçek `BM25IndexBuilder` + `BgeM3EmbeddingProvider` (CUDA float16 / max_tokens=768) + `DenseRetrievalService` + `HybridRetrievalService` (RRF `k=60`, candidate pool 50) + `SuitabilityRerankingService` akışına bağlandı. GPU inference yazma transaction'ı dışında çalıştırılıyor; `lexical_rank`, `lexical_score`, `dense_rank`, `dense_similarity`, `fused_score`, `excel_sheet_name`, `excel_row_number` korunuyor. Corpus yoksa sessiz başarı üretmek yerine açık hata döndürülüyor. |
| İstem Modülü & Kanıt Doğrulama | `packages/validation/claim_validator.py`, `apps/api/src/patent_api/main.py` | `DeterministicClaimValidator` içine modül düzeyinde kök/ek duyarlı teknik terim doğrulaması (`UNSUPPORTED_MODULE_TECHNICAL_FEATURE`) eklendi. İstem modülüne kanıtsız teknik özellik (ör. `"lazer modülü"`) eklendiğinde hem modül hem `assembled_text` güncellense dahi reddediliyor; dil düzenlemeleri geçiyor. `edit_claim_module`, `approve_final_draft` ve `export_docx` artık bağlı `ProtectionStrategy` ve `approved_terms` kontrollerini zorunlu kılıyor. `approve_analysis()` kaynak ID, span ID, excerpt ve SHA-256 hash eşleşmesini aynı kalıcı `SourceSpan` üzerinde denetliyor; `USER_STATEMENT` kanıtı boş olamıyor. |
| LangGraph, Worker & Recompute | `packages/graphs/workflow.py`, `apps/api/src/patent_api/worker.py`, `apps/api/src/patent_api/worker_cli.py`, `apps/api/src/patent_api/main.py` | `build_patent_drafting_graph()` aşama bazlı `stage_handlers` desteğiyle genişletildi. `PostgresJobWorker` arka plan heartbeat thread'i ve `version_checker` (`input_version` fencing) ile güçlendirildi. `worker_cli.py` içine gerçek `technical_extraction`, `corporate_retrieval`, `claim_assembly` handler'ları bağlandı. `POST/GET /projects/{project_key}/jobs` endpoint'leri eklendi. `review_analysis()` reddedilen unsurları da selective stale yayılımına dahil ediyor; yeni kaynak sürümü eski taslakları stale yapıyor. |
| Frontend UX | `apps/web/src/lib/api.ts`, `apps/web/src/features/projects/ProjectWorkspace.tsx` | Retrieval yöntemi rozeti (`Yöntem: hybrid_bm25_bge_m3_rrf`), `corpus_fingerprint`, BM25 / Dense (cosine) / RRF skorları, Excel kaynak konumu ve modül/doğrulama hata uyarıları (`UNSUPPORTED_MODULE_TECHNICAL_FEATURE`) arayüzde açıkça gösterildi. |
| Gerçek Tarayıcı & Regresyon Testleri | `apps/web/e2e/acceptance_24_steps.mjs`, `tests/integration/test_v1_integrated_end_to_end.py` | Gerçek Chrome (`playwright-core`) üzerinden 24 adımlık canlı kabul testi ve modül içi lazer engelleme, eksik `.env` container fallback ve worker `input_version` fencing regresyon testleri eklendi. |

---

## 2. Çalışan Servisler, Komutlar ve Adresler

### Tek Komutla Başlatma ve Durdurma

```powershell
# Başlatma (PostgreSQL + Migrations + FastAPI GPU BGE-M3 + Worker + Next.js)
powershell -ExecutionPolicy Bypass -File scripts/start_app.ps1

# Durdurma (PostgreSQL volume'leri korunur)
powershell -ExecutionPolicy Bypass -File scripts/stop_app.ps1
```

### Canlı Servis Adresleri

- **Frontend (Uzman Çalışma Alanı)**: `http://127.0.0.1:3000`
- **FastAPI Backend**: `http://127.0.0.1:8000` (`/health`, `/ready`, `/docs`)
- **Durable PostgreSQL Worker**: `patent_api.worker_cli` (`noop_health`, `technical_extraction`, `corporate_retrieval`, `claim_assembly`)
- **PostgreSQL 16 + pgvector**: `127.0.0.1:5432` (`patent_drafting`, Docker container `patent-drafting-db-1`)

---

## 3. Gerçek Hybrid Retrieval Kanıtları (9.034 Kurumsal Arama Dokümanı)

Canlı kabul projesi **`PRJ-E2E-347745`** üzerinde `corporate.search_representations` (`representation_type = 'B'`, `9.034` doküman, `source_import_id = 1`) ve `corporate.embedding_models` (`id = 1`, `BAAI/bge-m3`, CUDA `float16`, `max_tokens = 768`) kullanılarak çalıştırılan gerçek hybrid retrieval sonuçları (`workspace.retrieval_runs`):

| Sıra | Element ID | Yöntem | Corpus Fingerprint | Hit | En İyi Aday | BM25 Rank | Dense Rank | Cosine Sim | RRF Skoru |
|---:|---|---|---|---:|---|---:|---:|---:|---:|
| 1 | `el-govde-20` | `hybrid_bm25_bge_m3_rrf` | `3c90bc90e6aa...` | 5 | `kontrol ünitesi` | 8 | 32 | `0.7267` | `0.0256` |
| 2 | `el-sensor-10` | `hybrid_bm25_bge_m3_rrf` | `3c90bc90e6aa...` | 5 | `kontrol ünitesi` | 8 | 48 | `0.7324` | `0.0240` |
| 3 | `el-islemci-30` | `hybrid_bm25_bge_m3_rrf` | `3c90bc90e6aa...` | 5 | `kontrol ünitesi` | 29 | 2 | `0.7154` | `0.0274` |
| 4 (Recompute) | `el-sensor-10` | `hybrid_bm25_bge_m3_rrf` | `3c90bc90e6aa...` | 5 | `akış sensörü` | 2 | — | — | `0.0161` |

- İlk çalıştırmada tüm 3 unsur için BM25 + BGE-M3 dense + RRF birleşimi çalıştırıldı.
- Adım 19'da yalnızca `el-sensor-10` işlevi `"basıncı ölçen birim"` olarak değiştirildikten sonra Adım 23'te **yalnızca `el-sensor-10`** için 4. retrieval çalıştırıldı; `el-govde-20` ve `el-islemci-30` yeniden hesaplanmadı.
- Kurumsal öneriler `is_verified_invention_fact: false` olarak işaretli kalmış ve mevcut buluşun doğrulanmış teknik bilgisine otomatik dönüştürülmemiştir.

---

## 4. 24 Adımlık Gerçek Chrome Tarayıcı Kabul Testi Sonuçları

Komut: `cd apps/web && node e2e/acceptance_24_steps.mjs` — **Çıkış Kodu: `0`** (`46s`, Proje: `PRJ-E2E-347745`)

| Adım | Senaryo | Durum | Doğrulanan Kanıt |
|---:|---|---|---|
| 1 | Proje oluşturma | PASS | `PRJ-E2E-347745` (`Endüstriyel Sıcaklık Ölçüm Sistemi`) canlı UI'dan oluşturuldu. |
| 2 | Sentetik buluş belgesi yükleme | PASS | `storage/demo_synthetic_disclosure.md` yüklendi ve ayrıştırıldı. |
| 3 | Teknik unsur ve ilişki çıkarımı | PASS | LLM Gateway üzerinden `el-sensor-10`, `el-govde-20`, `el-islemci-30` çıkarıldı. |
| 4 | Kaynak kanıtları görüntüleme | PASS | Her unsurun kaynak alıntısı ve `source_id` değeri UI'da görüntülendi (`screenshots/01_extraction_and_evidence.png`). |
| 5 | Teknik analiz uzman onayı | PASS | Uzman onayı verildi; snapshot `approved` durumuna geçti. |
| 6 | Gerçek kurumsal hybrid retrieval | PASS | UI'da `Yöntem: hybrid_bm25_bge_m3_rrf` rozeti ve 9.034 dokümanlık corpus fingerprint görüntülendi. |
| 7 | Kurumsal tanım önerileri ve kaynakları | PASS | BM25, Dense (cosine), RRF skorları ve suitability gerekçeleri görüntülendi (`screenshots/02_hybrid_retrieval_bge_m3.png`). |
| 8 | Terminoloji seçimi ve onayı | PASS | Uzman terminoloji kararını onayladı. |
| 9 | Koruma stratejisi oluşturma ve onayı | PASS | Koruma stratejisi onaylandı. |
| 10 | Bağımsız ve bağımlı istem oluşturma | PASS | `İstem 1 (Bağımsız)` ve `İstem 2 (Bağımlı)` üretildi. |
| 11 | İstem modülü düzenleme | PASS | İstem 1 modülüne kanıtsız `" ve lazer modülü"` ifadesi girilip kaydedildi. |
| 12 | Kanıtsız teknik eklemenin engellenmesi | PASS | `UNSUPPORTED_MODULE_TECHNICAL_FEATURE` hatası verildi ve nihai onay HTTP 400 ile engellendi (`screenshots/03_ungrounded_laser_blocked.png`). |
| 13 | İstem doğrulaması | PASS | Kanıtlı dil düzenlemesi (`Sensor (sicaklik olcumu yapan birim)`) sonrası `Deterministik Doğrulama: GEÇTİ`. |
| 14 | Nihai uzman onayı | PASS | İstem taslağı uzman tarafından onaylandı. |
| 15 | Onaylı DOCX indirme ve doğrulama | PASS | Yetkili Bearer fetch ile `PRJ-E2E-347745_v1.docx` (`1.249` bayt) indirildi (`screenshots/04_v1_approved_docx.png`). |
| 16 | API, Worker ve Frontend yeniden başlatma | PASS | `stop_app.ps1` ve `start_app.ps1` ile tüm süreçler kapatılıp yeniden başlatıldı. |
| 17 | Kaydedilmiş projeye yeniden erişim | PASS | Sayfa yenilendiğinde `PRJ-E2E-347745` PostgreSQL'den eksiksiz yüklendi. |
| 18 | Teknik analiz aşamasına dönüş | PASS | `"Teknik Analize Dön"` ile `expert_technical_review` aşamasına dönüldü. |
| 19 | Unsur işlevi değişikliği | PASS | `el-sensor-10` işlevi `"basıncı ölçen birim"` olarak güncellenip onaylandı. |
| 20 | Etkilenen bağımlılıkların stale olması | PASS | UI uyarısı: `claim_draft:active, query:el-sensor-10, strategy:active, term:el-sensor-10` (`screenshots/05_selective_stale_propagation.png`). |
| 21 | Etkilenmeyen sonuçların korunması | PASS | `query:el-govde-20` ve `query:el-islemci-30` fresh olarak korundu. |
| 22 | Eski taslağın final export engeli | PASS | `Stale claim draft cannot be exported as final DOCX` (HTTP 400) ile reddedildi. |
| 23 | Yalnızca gerekli işlemlerin yeniden çalıştırılması | PASS | Selective hybrid retrieval (sadece `el-sensor-10`), terminoloji onayı ve istem üretimi tamamlandı. |
| 24 | Yeni onaylı DOCX çıktısı | PASS | `PRJ-E2E-347745_v2.docx` (`1.256` bayt) indirildi (`screenshots/06_v2_final_approved_docx.png`). |

### Tarayıcı Ekran Görüntüleri (Sentetik Veri)

- `docs/experiments/final_completion/screenshots/01_extraction_and_evidence.png`
- `docs/experiments/final_completion/screenshots/02_hybrid_retrieval_bge_m3.png`
- `docs/experiments/final_completion/screenshots/03_ungrounded_laser_blocked.png`
- `docs/experiments/final_completion/screenshots/04_v1_approved_docx.png`
- `docs/experiments/final_completion/screenshots/05_selective_stale_propagation.png`
- `docs/experiments/final_completion/screenshots/06_v2_final_approved_docx.png`

---

## 5. DOCX Çıktı Doğrulaması

- **v1 (`storage/e2e_downloads/PRJ-E2E-347745_v1.docx`)**: `1.249` bayt, geçerli OOXML ZIP, `word/document.xml` içinde `ONAYLI=True`, `basıncı=False`.
- **v2 (`storage/e2e_downloads/PRJ-E2E-347745_v2.docx`)**: `1.256` bayt, geçerli OOXML ZIP, `word/document.xml` içinde `ONAYLI=True`, `basıncı=True`.

---

## 6. Regresyon, Lint, Frontend Build ve Veritabanı Bütünlüğü

| Kontrol | Komut | Sonuç | Çıkış Kodu |
|---|---|---|---|
| Tam Pytest Regresyonu (PostgreSQL + Gerçek GPU BGE-M3) | `$env:RUN_POSTGRES_TESTS='1'; $env:RUN_EMBEDDING_TESTS='1'; $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; uv run --all-packages --group embedding python -m pytest -q --tb=short` | **`1128 passed, 0 failed, 0 skipped`** (`271.98s`) | `0` |
| Ruff Lint | `uv run --all-packages --group embedding python -m ruff check .` | `All checks passed!` | `0` |
| Frontend Typecheck & Production Build | `cd apps/web && npm run typecheck && npm run build` | `Compiled successfully` (`4/4` statik sayfa) | `0` |
| Git Diff Check | `git diff --check` | Temiz | `0` |

### Korunan Kurumsal Veritabanı Kayıt Sayıları

| Tablo | Kayıt Sayısı |
|---|---:|
| `public.source_imports` | `2` |
| `public.source_rows` | `15131` |
| `corporate.patent_contexts` | `340` |
| `corporate.definitions` | `9131` |
| `corporate.search_representations` | `27102` |
| `corporate.embedding_models` | `1` |
| `corporate.embedding_records` | `26392` |
| `corporate.representation_embeddings` | `27102` |

---

## 7. Harici Ön Koşullar ve Kalan Gerçek Sınırlar

1. **Canlı Harici LLM Kalite Doğrulaması**: `OpenAILLMProvider` ve `AnthropicLLMProvider` gerçek HTTP adapter'ları `LLMGateway` ve `PersistentWorkspaceService` içine bağlanmıştır; ancak ortamda yetkilendirilmiş canlı API anahtarı bulunmadığından canlı harici LLM çağrısı yapılmamıştır. Çalışan demo ve testler `SpanAwareMockLLMProvider` (`is_mock=True`) kullanır; bu sonuç gerçek LLM teknik anlama kalitesi olarak sunulmaz.
2. **Yerel OCR Runtime (`tesseract`)**: Taranmış veya karma PDF'ler `ocr_required` / `partial_ocr_required` + `missing_text_pages` olarak dürüstçe raporlanır; gerçek OCR çıkarımı için ortama `tesseract` kurulması gerekir.
3. **Uzman Gold Relevance Etiketleri**: Kurumsal retrieval için gerçek Recall@k / MRR / nDCG kalite ölçümü uzman etiket seti gerektirir.
4. **Senkron Pilot vs. Asenkron Worker Akışı**: `POST/GET /projects/{project_key}/jobs` ve `worker_cli.py` (gerçek `technical_extraction`, `corporate_retrieval`, `claim_assembly` handler'ları + heartbeat + `input_version` fencing) çalışır durumdadır; frontend butonları şu an etkileşimli pilot kolaylığı için doğrudan senkron API endpoint'lerini çağırmaktadır. Uzun süreli canlı LLM çağrılarında frontend'in `/jobs` polling akışına geçirilmesi sonraki adım olarak açıktır.
