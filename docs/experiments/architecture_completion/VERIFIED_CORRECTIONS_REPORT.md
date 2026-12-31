# VERIFIED CORRECTIONS REPORT — Independent Architecture Audit Remediation

- **Repository**: `C:\patent_drafting`
- **Branch**: `nalan`
- **Date**: 2026-12-29
- **Full Pytest Regression (PostgreSQL + Real GPU BGE-M3)**: **`1138 passed, 0 failed, 0 skipped`** (`229.33s`, exit code `0`)
- **Ruff Lint**: **`All checks passed!`** (exit code `0`)
- **Real Chrome 24-Step E2E (`PRJ-E2E-067060`)**: **`24 / 24 PASS`** (`44s`, exit code `0`)

---

## 1. Tespit Bazlı Düzeltme ve Doğrulama Tablosu

### 1.1. Model Gateway Güvenlik Açığı (Uzak OpenAI-Compatible Endpoint'in `LOCAL` Sınıflandırılması)
- **Kök Neden**: `LocalOpenAICompatibleLLMProvider`, verilen `base_url` uzak bir sunucu (Colab, ngrok, uzak GPU) olsa bile sabit `ProviderLocality.LOCAL` atıyordu; bu nedenle `GovernanceService.enforce_model_policy()` kısıtlı (`RESTRICTED`) verinin uzak sunucuya gönderilmesine izin veriyordu.
- **Düzeltilen Dosya**: `packages/models/llm_gateway.py`
- **Uygulanan Çözüm**: `classify_endpoint_locality(base_url)` eklendi; yalnızca loopback host'ları (`127.0.0.1`, `localhost`, `::1`) `ProviderLocality.LOCAL`, diğer tüm uzak adresler otomatik `ProviderLocality.EXTERNAL_API` olarak sınıflandırılıyor.
- **Regresyon Testi**: `tests/integration/test_verified_corrections.py::test_6_remote_openai_compatible_provider_is_blocked_for_restricted_data`
- **Gerçek Test Sonucu**: **PASS** (`https://remote-colab-gpu.example.com/v1` → `EXTERNAL_API` ve `RESTRICTED` veri `SecurityPolicyError` ile reddedildi; `http://127.0.0.1:11434/v1` → `LOCAL`).
- **Kalan Dış Bağımlılık**: Canlı harici API kalite testi için yetkili API anahtarı ve izinli veri gerekir (`BLOCKED`).

### 1.2. Gerçek Multimodal Görüntü Girişi, Non-Vision Reddi ve Gerçek SHA-256 İzlenebilirliği
- **Kök Neden**: `VisualAnalysisService` yalnızca dosya adı, şekil numarası ve metin ipuçlarını gönderiyor, gerçek görüntü baytlarını göndermiyor, metin dosyalarını reddetmiyor, exception durumunda sessiz fallback yapıyor ve tarifname üretiminde `source_sha256="0"*64` kullanıyordu.
- **Düzeltilen Dosyalar**: `packages/models/llm_gateway.py`, `packages/documents/parsing.py`, `deploy/migrations/014_workspace_fk_and_integrity.sql`, `apps/api/src/patent_api/repositories/project_repository.py`, `apps/api/src/patent_api/main.py`
- **Uygulanan Çözüm**:
  - `ImageAttachment` ve `LLMRequest.images` eklendi; `OpenAILLMProvider` (`image_url` data URI) ve `AnthropicLLMProvider` (`image` base64 blok) gerçek görsel bloklarını gönderiyor; `supports_vision=False` olan sağlayıcılar `ModelError` fırlatıyor.
  - `VisualAnalysisService` yalnızca `.png`/`.jpg`/`.jpeg` dosyalarını kabul ediyor (`.md`/`.txt` reddediliyor), diskten gerçek baytları okuyup SHA-256 doğruluyor, base64 `ImageAttachment` ile `LLMGateway`'e gönderiyor ve exception yutmuyor.
  - Migration 014 ile `workspace.visual_analyses` tablosuna gerçek `source_sha256` ve `source_version` kolonları eklendi; `"0"*64` sahte hash kaldırıldı.
  - `_parse_pdf` içinde `tesseract` + `pdftoppm` mevcutsa gerçek OCR çalıştıran pipeline eklendi; yoksa açıkça `ocr_required` / `partial_ocr_required` döndürülüyor.
- **Regresyon Testleri**: `test_1_real_image_reaches_provider_and_non_vision_or_text_rejected`, `test_full_architecture_api_lifecycle_with_visual_qa_prior_art_and_12_section_spec`, Chrome E2E (`demo_drawing.png`)
- **Gerçek Test Sonucu**: **PASS** (gerçek PNG baytları `LLMRequest.images[0]` içinde doğrulandı; `.md` → HTTP 400; non-vision provider → `ModelError`).
- **Kalan Dış Bağımlılık**: Canlı Vision LLM kalite testi için yetkili API anahtarı (`BLOCKED`), yerel OCR için `tesseract` + `pdftoppm` (`BLOCKED`).

### 1.3. Teknik Bilgi Aktarımında Veri Kaybı (`operating_principle`, `process_steps`, `alternatives`, `technical_field`)
- **Kök Neden**: `TechnicalExtractionAgent.extract()` yalnızca 4-tuple döndürdüğünden `operating_principle`, `process_steps`, `alternatives` ve `alternative_embodiment` snapshot'a taşınmıyordu; `project["technical_field"]` da snapshot'a aktarılmıyordu.
- **Düzeltilen Dosyalar**: `packages/agents/extraction.py`, `apps/api/src/patent_api/main.py`
- **Uygulanan Çözüm**: `StructuredExtractionResult` ve `extract_full()` eklendi; `run_extraction()` tüm bu alanları ve `project["technical_field"]` bilgisini `TechnicalKnowledgeSnapshot` kaydına eksiksiz aktarıyor.
- **Regresyon Testi**: `tests/integration/test_verified_corrections.py::test_2_structured_extraction_transfers_operating_principle_steps_and_alternatives`
- **Gerçek Test Sonucu**: **PASS**.
- **Kalan Dış Bağımlılık**: Yok (yapısal aktarım tam).

### 1.4. Eksik Bilgi Q&A Döngüsü (Referans Numarası, Çelişki Çözümü, Onay Temizleme ve Blokaj)
- **Kök Neden**: `apply_expert_answer()` referans numarası ve çelişki cevaplarını `expert_clarification` özelliğine ekliyor, hedef alanı güncellemiyor, önceki `approved_by` onayını temizlemiyor ve kritik açık sorular varken istem üretimini engellemiyordu.
- **Düzeltilen Dosyalar**: `packages/knowledge/reconciliation.py`, `apps/api/src/patent_api/repositories/project_repository.py`, `apps/api/src/patent_api/main.py`
- **Uygulanan Çözüm**:
  - `q:ref:*` doğrudan `element.reference_numbers` değerini güncelliyor; `q:conflict:*` çelişkili önermeleri çözüyor; teknik değişiklik sonrası `approved_by=None` yapılıyor.
  - `list_or_generate_questions()` güncel `analysis_version_id` ile filtreleniyor; `approve_strategy_and_assemble()` açık `high`-öncelikli soru varken işlemi reddediyor.
- **Regresyon Testi**: `tests/integration/test_verified_corrections.py::test_3_expert_qa_updates_reference_number_resolves_conflict_and_clears_approval` + Chrome E2E Step 5 (Q&A sonrası yeniden analiz onayı zorunluluğu canlı doğrulandı).
- **Gerçek Test Sonucu**: **PASS** (`reference_numbers == ("20",)`, `approved_by is None`).
- **Kalan Dış Bağımlılık**: Yok.

### 1.5. Önceki Teknik Negasyon / Semantik Eşleştirme ve Koruma Stratejisi Alternatifleri
- **Kök Neden**: `PriorArtAnalysisService` salt token örtüşmesi kullandığından `"Sensör sıcaklığı ölçmez."` ifadesini `"Benzer"`, `"Isı algılayıcısı ortamın termal değerini tespit eder."` ifadesini `"Kanıtlanamadı"` olarak sınıflandırıyordu. `generate_strategy_alternatives()` ilk 1–2 unsuru seçiyor ve `process_steps` olmasa da yöntem istemi öneriyordu.
- **Düzeltilen Dosyalar**: `packages/drafting/prior_art.py`, `packages/drafting/claims.py`, `apps/api/src/patent_api/main.py`
- **Uygulanan Çözüm**:
  - Polarite/negasyon tespiti (`_has_negation`), Türkçe kavram eşleştirme ve opsiyonel `embed_fn` kosinüs benzerliği eklendi; negasyon içeren ifade asla `"similar"` sayılmıyor (`"different"`). Eski analiz sürümüne ait prior-art raporları yeni analizle yeniden etiketlenmiyor ve `stale` işaretleniyor.
  - `generate_strategy_alternatives()` doğrulanmış ilişkisel derece ve onaylı prior-art farklarına göre sıralıyor; `snapshot.process_steps` boşsa yöntem istemi üretmiyor (`narrow_apparatus` öneriyor).
- **Regresyon Testi**: `tests/integration/test_verified_corrections.py::test_4_prior_art_negation_synonyms_and_no_method_claim_without_process_steps`
- **Gerçek Test Sonucu**: **PASS** (`"Sensör sıcaklığı ölçmez."` → `different`; `"fakat bulunmaz"` → `different`; `"Isı algılayıcısı..."` → `similar/uncertain`; `process_steps` boşken `method` istemi yok).
- **Kalan Dış Bağımlılık**: Uzman etiketli önceki teknik karşılaştırma değerlendirmesi (`BLOCKED`).

### 1.6. Tarifname Doğrulama Açıkları (Lazer, 9999 °C, İstem Drift, Negasyon, Sürüm/Proje Uyuşmazlığı)
- **Kök Neden**: `SpecificationConsistencyValidator` bölüm içeriğini kanıtlı teknik bilgiyle doğrulamıyor, `claims` bölümünün değiştirilmesini, işlevin olumsuzlanmasını, kanıtsız sayısal değerleri ve yanlış proje/sürüm bilgilerini yakalamıyordu.
- **Düzeltilen Dosyalar**: `packages/drafting/specification.py`, `apps/api/src/patent_api/main.py`
- **Uygulanan Çözüm**:
  - `SPEC_PROJECT_MISMATCH`, `SPEC_STALE_ANALYSIS_VERSION`, `SPEC_STALE_CLAIM_VERSION`, `SPEC_UNAPPROVED_CLAIM_DRAFT`, `SPEC_CLAIMS_SECTION_DRIFT`, `SPEC_UNSUPPORTED_TECHNICAL_FEATURE`, `SPEC_UNSUPPORTED_NUMERIC_VALUE_OR_UNIT`, `SPEC_FUNCTION_NEGATION_CONFLICT` kuralları eklendi.
  - `approve_specification()` ve `export_full_patent_docx()` artık `require_approved_claims=True` zorunlu kılıyor; `JurisdictionRuleSet` taslak şablon olarak (`draft_template_requires_legal_review`) açıkça etiketlendi.
- **Regresyon Testi**: `tests/integration/test_verified_corrections.py::test_5_specification_validator_rejects_all_five_audit_attacks`
- **Gerçek Test Sonucu**: **PASS** (5/5 saldırı senaryosunun tamamı reddedildi).
- **Kalan Dış Bağımlılık**: Ülke bazlı resmi hukuki kural doğrulaması patent vekili incelemesi gerektirir (`BLOCKED`).

### 1.7. Gerçek LangGraph Orkestrasyonu, Bounded Repair & Duplicate Decision Koruması
- **Kök Neden**: `build_patent_drafting_graph` içindeki `repair_attempts` ve `processed_decision_ids` alanları iş mantığı olarak çalışmıyor ve API üzerinden çağrılmıyordu.
- **Düzeltilen Dosyalar**: `packages/graphs/workflow.py`, `apps/api/src/patent_api/main.py`
- **Uygulanan Çözüm**: `step_node()` içinde duplicate `incoming_decision_id` reddi (`ValueError`), `needs_repair` ile `max_repair_attempts` sınırlı kontrollü geri dönüş ve PostgreSQL `workspace.workflow_checkpoints` kalıcılıklı `POST /projects/{project_key}/workflow/advance` endpoint'i bağlandı.
- **Regresyon Testi**: `tests/integration/test_verified_corrections.py::test_7_langgraph_duplicate_decision_guard_bounded_repair_and_pg_checkpoint`
- **Gerçek Test Sonucu**: **PASS**.
- **Kalan Dış Bağımlılık**: Yok.

### 1.8. Migration 014, Per-Representation A/B/C Bağımlılıkları ve Worker `input_version` Kapsamı
- **Kök Neden**: Re-extraction sırasında bağımlılık sürümleri `1`'e sıfırlanıyor, A/B/C retrieval tazeliği ayrı tutulmuyordu, Migration 013'te `patent_specifications.claim_draft_id` ve `prior_art_analyses.source_id` composite FK'ları eksikti ve worker `input_version` kontrolü `visual_analysis`, `prior_art_analysis`, `specification_generation` job'larını kapsamıyordu.
- **Düzeltilen Dosyalar**: `deploy/migrations/014_workspace_fk_and_integrity.sql`, `apps/api/src/patent_api/main.py`, `apps/api/src/patent_api/worker_cli.py`
- **Uygulanan Çözüm**: Migration 014 composite FK'ları eklendi; re-extraction mevcut düğüm sürümlerini artırır; her retrieval çalıştırıldığında `query:{A|B|C}:{element_id}` düğümü ayrı izlenir; `build_input_version_checker` tüm 6 domain job tipini kapsar.
- **Gerçek Test Sonucu**: Migration 014 uygulandı, Chrome E2E Step 20'de `query:B:el-sensor-10` seçici stale doğrulandı, **`1138 passed, 0 failed, 0 skipped`**.
