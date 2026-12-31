# REAL DOCUMENT PILOT AND SYSTEM EVALUATION READINESS REPORT

**Proje:** `C:\patent_drafting` (Branch: `nalan`)  
**Kapsam:** Phase 1 (Kalan Doğrulanmış Açıkların Kapatılması), Phase 2 (15 Aşamalı Pilot Çalıştırma), Phase 3 (Çok Eksenli Deney Çerçevesi), Phase 4 (Bilimsel Değerlendirme Hazırlık Raporu)  
**Veri Gizliliği Notu:** Bu pilotta hiçbir gerçek TUSAŞ / DaVinci gizli verisi harici bir API'ye gönderilmemiştir. Pilot belge açık, sentetik bir teknik buluş bildirimidir; kurumsal RAG aşamaları yalnızca yerel PostgreSQL + yerel GPU `BAAI/bge-m3` üzerinde offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) çalıştırılmıştır.

---

## 1. Kullanılan Belge ve Model Konfigürasyonu

| Parametre | Değer |
|---|---|
| **Kullanılan Pilot Belge** | `docs/experiments/pilot_samples/synthetic_aerospace_thermal_valve_disclosure.md` (Sentetik Havacılık / Endüstriyel Termal Basınç Dengeleme Düzeneği Buluş Bildirimi) |
| **Belge SHA-256** | `a7190e996ae5f9747c0e8363f9f64fe5a1e096a68f656cc4c80f1f98b16ffd80` |
| **Sentetik Önceki Teknik Belgesi** | `EP-SYNTH-001 (Sentetik Referans)` — yalnızca pasif mekanik yaylı çek valf ve giriş basınç sensörü içeren referans metin |
| **Çıkarım / LLM Sağlayıcısı** | `mock` (`mock-llm` / `mock-span-extractor-v1`, `locality=mock`, **`is_mock_llm=True`**) — **DİKKAT:** Bu çıktı gerçek LLM kalite değerlendirmesi değildir; yalnızca uçtan uca entegrasyon ve deterministik çalışma doğrulamasıdır. |
| **Kurumsal Embedding Modeli (Gerçek)** | `BAAI/bge-m3`, Revision `5617a9f61b028005a4858fdac845db406aefb181`, 1024 boyut, CLS pooling, L2 normalize, CUDA `float16` inference, PostgreSQL `pgvector` `float32` depolama |
| **Kurumsal Arama Corpus'u (Gerçek)** | `corporate.search_representations`: **27.102** kayıt (`A: 9.034`, `B: 9.034`, `C: 9.034`), `corporate.embedding_records`: **26.392**, `corporate.representation_embeddings`: **27.102** |
| **Tekrarlanabilir Çalıştırma Komutu** | `$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; uv run python scripts/run_real_document_pilot.py` |
| **Üretilen Pilot Kanıt Dosyaları** | `docs/experiments/pilot_results.json`, `docs/experiments/pilot_human_review_draft.docx` |

---

## 2. Phase 1 — Kapatılan Doğrulanmış Bütünlük Açıkları

Aşağıdaki 5 açık kapatılmış ve `tests/integration/test_pilot_and_phase1_defects.py` içinde doğrudan regresyon testleriyle doğrulanmıştır:

1. **`verify_snapshot_evidence_integrity` (`packages/knowledge/reconciliation.py`):**
   - `sha256:` ön eki en az 16 hex karakter olacak şekilde zorunlu kılındı (tek karakterlik ön ek reddedilir).
   - `page_number` eşleşmesi sıkılaştırıldı.
   - `USER_STATEMENT` kanıtlarında metin, `expert_id` ve `related_element_id` alanlarının `workspace.expert_statements` içindeki aynı kalıcı kayıtla eşleşmesi zorunlu kılındı; bir unsurun uzman beyanının başka bir unsur için kullanılması engellendi.
   - `VISUAL_OBSERVATION` kanıtlarında `figure_number`, `source_id`, `source_version` ve `source_sha256` (≥16 hex) alanlarının aynı kalıcı görsel analiz kaydıyla eşleşmesi zorunlu kılındı.
2. **`SpecificationConsistencyValidator` ve Final Export (`packages/drafting/specification.py`, `apps/api/src/patent_api/main.py`):**
   - `reference_numerals` bölümünde `:` içermeyen kanıtsız satırlar `SPEC_INVALID_REFERENCE_NUMERAL` ile reddedilir.
   - `"10: Sıcaklık Sensörü ve lazer modülü"` gibi kısmen geçerli etiketler `SPEC_UNSUPPORTED_TECHNICAL_FEATURE` ile reddedilir.
   - `PatentSpecificationGenerator` özet (`abstract`) bölümünde `technical_effect` boşken kanıtsız `'kararlı teknik çalışma'` ifadesi üretmeyecek şekilde düzeltildi.
   - `export_full_patent_docx(..., allow_unapproved_preview=False)` nihai dışa aktarım öncesi tüm doğrulayıcıları (`require_approved_claims=True`) yeniden çalıştırır.
3. **Worker & API Transactional Version Fencing (`apps/api/src/patent_api/main.py`, `apps/api/src/patent_api/worker_cli.py`):**
   - `approve_strategy_and_assemble` (`claim_assembly`), `run_prior_art_analysis` (`prior_art_analysis`) ve `generate_specification` (`specification_generation`) servislerine transactional `fencing_guard` eklendi ve worker handler'larına bağlandı. Lease kaybeden veya eski sürüme ait worker işlemi veritabanına hiçbir kayıt yazamaz.
4. **Q&A ve Yeniden Çıkarım (`apps/api/src/patent_api/main.py`):**
   - Yeniden çıkarım ve Q&A güncellemeleri etkilenen unsur için `query:A:<el>`, `query:B:<el>`, `query:C:<el>` düğümlerinin tamamını `stale=True` işaretler.
   - Eski `analysis_version_id`'ye ait açık sorulara cevap verilmesi reddedilir (`ValueError`).
5. **LangGraph Güncel Sürüm Kontrolü (`apps/api/src/patent_api/main.py`):**
   - `advance_workflow_via_langgraph` içinde `corporate_retrieval`, `prior_art_analysis`, `claim_assembly` ve `specification_generation` handler'ları yalnızca **güncel** `analysis_version_id` ve `claim_draft_id` ile eşleşen kayıtları geçerli sayar; önceki sürüme ait kayıtlar aşamayı `completed` yapamaz.

---

## 3. Phase 2 — 15 Aşamalı Pilot Çalıştırma Sonuçları

| # | Aşama | Durum | Gerçek / Mock | Ölçülen Süre & Özet Çıktı |
|---:|---|---|---|---|
| 1 | Belge kaydı ve parsing | **PASS** | Gerçek | `37.78 ms`, `source_id=PRJ-PILOT-...-v1`, `7` paragraf span'ı |
| 2 | Kaynak ve span kimliklerinin oluşturulması | **PASS** | Gerçek | Tüm 7 span için deterministik `span_id` ve `excerpt_sha256` üretildi |
| 3 | Teknik bilgi çıkarımı | **PASS** | **MOCK LLM** | `45.88 ms`, `mock-span-extractor-v1` ile 4 unsur + 1 önerme (gerçek LLM kalitesi değil) |
| 4 | Universal Element Model oluşturulması | **PASS** | Gerçek şema + Mock çıkarım | 4 `UniversalElement` (`Gövde (10)`, `Sensörü (20)`, `Ünitesine (50)`, `Mekanizması (60)`) |
| 5 | Qualified Technical Propositions oluşturulması | **PASS** | Gerçek şema + Mock çıkarım | `prop-rel-1`: `el-g_vde-10` — `etkileşir` → `el-sens_r-20` (kanıt bağlantılı) |
| 6 | Eksik bilgi ve çelişki tespiti | **PASS** | Gerçek | 5 açık soru üretildi (`1 medium`: çalışma prensibi, `4 low`: typed properties) |
| 7 | Uzman soru-cevap mekanizması | **PASS** | Gerçek altyapı (Uzman onayı bekliyor) | Kritik bloklayıcı soru olmadığı için otomatik yanıt uygulanmadı; 5 soru uzman yanıtı bekliyor |
| 8 | Kurumsal A/B/C retrieval | **PASS** | **GERÇEK** (9.034 doküman + CUDA BGE-M3) | A, B, C temsillerinin tümünde `hybrid_bm25_bge_m3_rrf` ile 5'er aday + Excel satır izlenebilirliği döndü |
| 9 | Unsur tanımı önerileri | **PASS** | Gerçek altyapı (Uzman onayı bekliyor) | 4 unsur için terminoloji kaydı oluşturuldu; gerçek uzman onayı gereklidir |
| 10 | Önceki teknik karşılaştırması | **PASS** | Gerçek | `24.90 ms`, `EP-SYNTH-001` ile 4 karşılaştırma satırı, 2 ayırt edici teknik özellik adayı |
| 11 | Koruma stratejisi alternatifleri | **PASS** | Gerçek | 3 strateji alternatifi üretildi (Geniş Sistem, Dengeli/Ayırt Edici, Dar Aparat) |
| 12 | İstem üretimi | **PASS** | Gerçek montaj (Mock çıkarım girdisi) | `26.37 ms`, 1 bağımsız + 1 bağımlı istem (`status=draft`) |
| 13 | Tarifname üretimi | **PASS** | Gerçek | `27.17 ms`, 12 standart bölüm (`TR-SMK`, `status=in_review`) |
| 14 | Tutarlılık doğrulaması | **PASS** | Gerçek | `DeterministicClaimValidator: PASS`, `SpecificationConsistencyValidator: PASS` (0 hata) |
| 15 | İnsan incelemesine sunulabilen draft DOCX | **PASS** | Gerçek | Onaysız final export **engellendi** (`final_unapproved_export_blocked=True`); filigranlı inceleme taslağı `pilot_human_review_draft.docx` (`2.290 B`) üretildi |

### 3.1. Çıkarılan Unsurlar, İlişkiler ve Kaynak Kanıtları (Mock Extractor)

| Element ID | Kanonik Ad | Ref No | Kategori | Bağlı Kaynak Kanıtı (`original_location`) |
|---|---|---:|---|---|
| `el-g_vde-10` | Gövde | `10` | `housing` | `v1\|...:para:4\|sha256:c8753d7f0307ebd7\|para:4` |
| `el-sens_r-20` | Sensörü | `20` | `sensor` | `v1\|...:para:5\|sha256:db23d520b309b44d\|para:5` |
| `el-nitesine-50` | Ünitesine | `50` | `general_component` | `v1\|...:para:5\|sha256:db23d520b309b44d\|para:5` |
| `el-mekanizmas-60` | Mekanizması | `60` | `general_component` | `v1\|...:para:6\|sha256:c3133914c95e17bd\|para:6` |

- **Önerme / İlişki:** `prop-rel-1` (`el-g_vde-10` — `etkileşir` → `el-sens_r-20`, 1 doğrulanmış kaynak kanıtı).
- **Önemli Bilimsel Gözlem:** Deterministik `mock-span-extractor-v1` yalnızca basit regex desenleriyle çalıştığı için `"Sıcaklık Sensörü"` yerine `"Sensörü"`, `"Kontrol Ünitesi"` yerine `"Ünitesine"` ve 6 unsurun 4'ünü çıkarabilmiş, `typed_property_count=0` bırakmıştır. Gerçek bir LLM (OpenAI / Anthropic / Local LLM) olmadan yüksek kaliteli semantik çıkarım yapılamayacağı bu pilot çıktısında doğrudan gözlemlenmiştir.

### 3.2. Gerçek Kurumsal RAG Sonuçları (`el-g_vde-10` Örneği, 9.034 Doküman)

| Temsil | Corpus Fingerprint (İlk 16) | En Üst 3 Kurumsal Eşleşme (`definition_id` / Unsur / Patent Başlığı / Excel Satırı) |
|---|---|---|
| **A** (`NAME_ONLY`) | `624b8fb174f8813b` | `8079` `akış sensörü` (*Soğutma Havası Ölçüm Sistemi*, `Sheet1:8043`, `RRF=0.0291`, `dense=0.6615`); `7361` `kılavuz plakası` (*Faydalı Yük Bırakma Mekanizması*, `Sheet1:7324`); `446` `algılayıcı` (*hava aracı*, `Sheet1:409`) |
| **B** (`NAME_DEF`) | `3c90bc90e6aa222c` | `5201` `gövde` (*kapak hareket mekanizması*, `Sheet1:5164`, `dense=0.7297`); `8068` `akış sensörü` (*Soğutma Havası Ölçüm Sistemi*, `Sheet1:8032`, `BM25=9.50`); `873` `plaka` (*levha şekillendirme sistemi*, `Sheet1:836`) |
| **C** (`NAME_DEF_CTX`) | `6a46ef5f83bb1139` | `255` `gövde` (*kompozit parça üretim sistemi*, `Sheet1:218`, `dense=0.7671`); `8068` `akış sensörü` (*Soğutma Havası Ölçüm Sistemi*, `Sheet1:8032`, `BM25=9.74`); `8065` `akış sensörü` (*Soğutma Havası Ölçüm Sistemi*, `Sheet1:8029`) |

---

## 4. Phase 3 — Çok Eksenli Deney Çerçevesi Sonuçları

### 4.1. Retrieval Karşılaştırma Matrisi: `(BM25, Dense, Hybrid)` × `(A, B, C)`

Gerçek 27.102 temsilli PostgreSQL + CUDA `BAAI/bge-m3` üzerinde 3 pilot unsur sorgusu (`k=10`) ile ölçülen operasyonel değerler (`docs/experiments/pilot_results.json`):

| Deney Grubu | Mod | Sorgu | Coverage | Mean Latency (ms) | P95 Latency (ms) | Recall@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `retrieval_bm25_A` | `operational_measured` | 3 | 1.00 | 3.232 | 4.252 | `null` *(gold yok)* | `null` | `null` |
| `retrieval_dense_A` | `operational_measured` | 3 | 1.00 | 85.328 | 87.510 | `null` *(gold yok)* | `null` | `null` |
| `retrieval_hybrid_A` | `operational_measured` | 3 | 1.00 | 83.779 | 89.685 | `null` *(gold yok)* | `null` | `null` |
| `retrieval_bm25_B` | `operational_measured` | 3 | 1.00 | 3.458 | 4.323 | `null` *(gold yok)* | `null` | `null` |
| `retrieval_dense_B` | `operational_measured` | 3 | 1.00 | 80.489 | 85.562 | `null` *(gold yok)* | `null` | `null` |
| `retrieval_hybrid_B` | `operational_measured` | 3 | 1.00 | 118.705 | 193.730 | `null` *(gold yok)* | `null` | `null` |
| `retrieval_bm25_C` | `operational_measured` | 3 | 1.00 | 5.013 | 5.845 | `null` *(gold yok)* | `null` | `null` |
| `retrieval_dense_C` | `operational_measured` | 3 | 1.00 | 95.630 | 118.338 | `null` *(gold yok)* | `null` | `null` |
| `retrieval_hybrid_C` | `operational_measured` | 3 | 1.00 | 86.690 | 89.553 | `null` *(gold yok)* | `null` | `null` |

### 4.2. LLM Sağlayıcı Karşılaştırma Tablosu

| Sağlayıcı | Model | Locality | Durum | Evidence Correctness | Claim Grounding | Spec Consistency | Extraction / Relation F1 | Latency / Tokens | Not |
|---|---|---|---|---:|---:|---:|---|---|---|
| `mock` | `mock-span-extractor-v1` | `mock` | **PASS** *(operational)* | `1.0` | `1.0` | `True` | `null` *(gold yok)* | `45.88 ms` / `0 tok` | Yalnızca deterministik pipeline testi; gerçek LLM kalitesi değildir |
| `openai` | `gpt-4o` | `external_api` | **BLOCKED** | `null` | `null` | `null` | `null` | `null` | `OPENAI_API_KEY` ortam değişkeni tanımlı değil |
| `anthropic` | `claude-3-5-sonnet-latest` | `external_api` | **BLOCKED** | `null` | `null` | `null` | `null` | `null` | `ANTHROPIC_API_KEY` ortam değişkeni tanımlı değil |
| `local_openai` | `unconfigured-local-llm` | `local` | **BLOCKED** | `null` | `null` | `null` | `null` | `null` | `LOCAL_LLM_BASE_URL` tanımlı değil (çalışan yerel LLM sunucusu yok) |

---

## 5. Uzman Onayı Bekleyen Çıktılar ve Gerçek Model Deneyleri İçin Eksik Bağımlılıklar

### 5.1. Uzman Onayı Bekleyenler
- **Teknik Analiz ve 5 Açık Eksik Bilgi Sorusu:** Çalışma prensibi özeti (`q:operating_principle`), 4 unsurun yapısal/malzeme/çalışma koşulu özellikleri ve belgede açık bırakılan emniyet valf konumu.
- **Kurumsal Terminoloji ve Tanım Seçimleri:** 4 unsur için kurumsal A/B/C eşleşmelerinden nihai terim/tanım onayı.
- **Önceki Teknik Karşılaştırması:** `EP-SYNTH-001` referansına göre önerilen 2 ayırt edici teknik özellik adayının değerlendirilmesi.
- **Koruma Stratejisi, İstemler ve Tarifname:** Nihai patent DOCX dışa aktarımı şu an sistem tarafından **bilinçli olarak blokludur**; yalnızca filigranlı inceleme taslağı (`pilot_human_review_draft.docx`) oluşturulmuştur.

### 5.2. Gerçek Bilimsel Deneyler İçin Eksik Harici Bağımlılıklar (`BLOCKED`)
1. **Canlı LLM Erişimi:** Sentetik/izinli veri deneyleri için `OPENAI_API_KEY` ve/veya `ANTHROPIC_API_KEY`; gizli kurumsal belgeler için yerel GPU/sunucu üzerinde OpenAI-compatible uç nokta (`LOCAL_LLM_BASE_URL` — örn. Ollama / vLLM).
2. **Uzman Altın Etiketleri (Gold Labels):** `Recall@k`, `MRR`, `nDCG@k` ile `Element/Relation Precision-Recall-F1` metrikleri için patent uzmanları tarafından puanlanmış değerlendirme veri seti (`packages/evaluation/experiment_runner.py` içindeki `export_expert_evaluation_form_template()` şeması hazırdır).
3. **Yerel OCR Motoru (Taranmış PDF'ler İçin):** Tesseract / PaddleOCR kurulumu yapılmadığından taranmış PDF sayfaları `BLOCKED` olarak raporlanır.
4. **Vision-Capable LLM (Teknik Çizim Analizi İçin):** Gerçek teknik çizimlerden görsel gözlem çıkarmak için görsel destekli bir LLM sağlayıcısı gereklidir.

---

## 6. Doğrulama, Regresyon Testleri, Frontend Build ve Veritabanı Bütünlüğü

| Kontrol | Sonuç | Detay |
|---|---|---|
| **Tam Pytest Regresyonu** (`RUN_POSTGRES_TESTS=1`, `RUN_EMBEDDING_TESTS=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) | **PASS** | **`1148 passed, 0 failed, 0 skipped`** (`232.84 s`) |
| **Phase 1 Yeni Regresyon Testleri** (`tests/integration/test_pilot_and_phase1_defects.py`) | **PASS** | `5 passed` |
| **Ruff Linter** (`uv run ruff check .`) | **PASS** | `All checks passed!` |
| **Next.js TypeScript & Production Build** (`apps/web`: `npm run typecheck && npm run build`) | **PASS** | `0` hata, 4 statik/uygulama sayfası başarıyla derlendi |
| **Kurumsal Veritabanı Kayıt Sayıları** | **100% KORUNDU** | `source_imports=2`, `source_rows=15131`, `patent_contexts=340`, `definitions=9131`, `search_representations=27102`, `embedding_models=1`, `embedding_records=26392`, `representation_embeddings=27102` |
| **Migration 001–014 Bütünlüğü** | **KORUNDU** | Hiçbir uygulanmış migration dosyası değiştirilmedi |
