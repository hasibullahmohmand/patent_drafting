# DEV EVALUATION FRAMEWORK REPORT — OPENROUTER, LOCAL TRACING, LLM-AS-A-JUDGE AND ABLATION STUDIES

**Repository:** `C:\patent_drafting`  
**Branch:** `dev/evaluation-framework` (`nalan` üzerinden açıldı; `main` branch'ine commit/merge/push yapılmadı)  
**Üretim İzolasyonu:** `PATENT_EVAL_ENABLED=0` ve `PATENT_TRACING_ENABLED=0` (production'da varsayılan olarak kapalı)  
**LangSmith Bulut Politikası:** LangSmith bulut servisi kullanılmamaktadır; API anahtarı istenmemiştir; hiçbir trace/değerlendirme verisi buluta gönderilmez.

---

## 1. Phase Bazlı Durum Özeti

| Phase | Kapsam | Durum | Açıklama |
|---|---|---|---|
| **Phase 1** | Branch (`dev/evaluation-framework`) & LangChain Skills | **PASS** | `nalan` üzerinden açıldı; mevcut uncommitted değişiklikler korundu; `.agents/skills/langchain-eval-local/SKILL.md` eklendi (`langchain-core 1.9.8`, `langgraph 0.6.11`, LangSmith yok). |
| **Phase 2** | OpenRouter Provider & Katalog Sorgulama | **PASS (Adapter & Katalog) / BLOCKED (Canlı Çağrı)** | `OpenRouterLLMProvider`, `OpenRouterConfig`, `fetch_openrouter_models`, `fetch_openrouter_key_quota` eklendi. Public `/api/v1/models` ile **491** model içinden **18 ücretsiz** model canlı sorgulandı. `OPENROUTER_API_KEY` yerel `.env` içinde tanımlı olmadığı için canlı API deneyi `BLOCKED`. |
| **Phase 3** | Local Trace & Span Collection | **PASS** | `LocalTraceCollector` + `LocalTraceCallbackHandler` + `LLMGateway(trace_hook=...)` ile 26 domain operasyonu, nested span, paralel thread, retry, interrupt, deduplication ve secret redaction doğrulandı (`24` trace, `392` span JSONL kaydedildi). |
| **Phase 4** | Development & Holdout Dataset | **PASS** | 4 development (`CASE-DEV-01..04`) + 2 holdout (`CASE-HOLD-01..02`) sentetik vaka, 10 teknik senaryo türü, `document_hash`, `assert_no_gold_leakage` ve `synthetic_dev_reference_not_expert_approved` etiketi. |
| **Phase 5** | Node-Level Evaluators & LLM-as-a-Judge | **PASS (Altyapı & Mock Kalibrasyon) / BLOCKED (Canlı Judge)** | Deterministik, referans tabanlı ve `LLMJudgeService` oluşturuldu. Sentetik adversarial kalibrasyon (`4/4 = 1.0`, offline mock judge). `is_expert_approval=False` sabittir. |
| **Phase 6** | Error Propagation Analysis (E2E vs Isolated) | **PASS** | 10 hata sınıfı; `root_cause_error` vs `propagated_upstream_error` vs `independent_downstream_error` ayrımı doğrulandı. |
| **Phase 7** | Repeated Experiments & EDD Cycle | **PASS (Offline EDD) / BLOCKED (Canlı OpenRouter)** | 4 vaka × 3 tekrar ile RED → GREEN EDD döngüsü çalıştırıldı; API kota hesabı (`96` nominal, `216` worst-case) deney öncesi hesaplandı. |
| **Phase 8** | Controlled RAG Ablation Studies | **PASS** | Corpus temsili (`A=DEFINITION_ONLY`, `B=NAME_DEFINITION`, `C=CONTEXTUAL`) ile 7 sorgu/bağlam varyasyonu ayrı eksenlerde kontrollü test edildi. |
| **Phase 9** | Automated Excel Reporting (10 Sheet + Charts) | **PASS** | `docs/experiments/dev_evaluation_report.xlsx` (`openpyxl 3.1.5`) 10 worksheet, 3 grafik ve `trace_id`/`span_id`/`case_id` bağlarıyla üretildi. |
| **Phase 10** | Security & Isolation | **PASS** | `RESTRICTED` veri OpenRouter generator/judge çağrılarında `SecurityPolicyError` ile bloklanır; tüm log/trace/Excel hücreleri `sanitize_log_text` ile maskelenir. |
| **Phase 11** | Validation & Regression | **PASS (Unit/Eval/CUDA) / BLOCKED (Docker PG)** | `901 passed, 0 failed, 252 skipped` (`1153` toplam test = `1148` baseline + `5` yeni kabul testi); 252 PostgreSQL testi sunucu yeniden başlatımı sonrası Docker Desktop kapalı olduğu için atlandı. `Ruff: All checks passed!`. |

---

## 2. Eklenen ve Değiştirilen Dosyalar

- **Değiştirilenler:**
  - `packages/models/llm_gateway.py` — `OpenRouterLLMProvider`, `OpenRouterConfig`, `OpenRouterModelInfo`, `OpenRouterKeyQuota`, `fetch_openrouter_models`, `fetch_openrouter_key_quota`, `LLMGateway(..., trace_hook=...)`, `LLMRequest.seed`, `LLMResponse.actual_provider` / `estimated_cost_usd`.
  - `.env.example` — `PATENT_EVAL_ENABLED=0`, `PATENT_TRACING_ENABLED=0`, `OPENROUTER_API_KEY`, `OPENROUTER_GENERATOR_MODEL`, `OPENROUTER_JUDGE_MODEL`.
- **Eklenenler:**
  - `.agents/skills/langchain-eval-local/SKILL.md` — Resmi `langchain-ai/langchain-skills` desenlerinin offline/local uyarlaması.
  - `packages/evaluation/tracing.py` — `LocalTraceCollector`, `LocalTraceCallbackHandler`, `SpanRecord`, `TraceSummary`, 26 domain operasyonu, JSONL depolama.
  - `packages/evaluation/datasets.py` — `dev-eval-v1.0` (4 dev + 2 holdout vaka), `assert_no_gold_leakage`, sentetik açık retrieval corpus.
  - `packages/evaluation/evaluators.py` — Deterministik, referans tabanlı ve `LLMJudgeService` + adversarial kalibrasyon.
  - `packages/evaluation/edd_engine.py` — 10 hata sınıfı, E2E vs Isolated `classify_error_propagation`, `estimate_experiment_api_calls`, `aggregate_node_metrics`, `compare_before_after`.
  - `packages/evaluation/ablation.py` — `A/B/C` corpus temsili ve 7 sorgu/bağlam varyasyonu kontrollü ablation motoru.
  - `packages/evaluation/excel_report.py` — 10 worksheet + 3 grafikli `openpyxl` XLSX rapor üreticisi.
  - `scripts/run_dev_evaluation_suite.py` — Uçtan uca tekrarlanabilir EDD, trace, judge kalibrasyon, ablation ve Excel çalıştırıcısı.
  - `tests/integration/test_dev_evaluation_framework.py` — 5 kapsamlı kabul ve birim testi.

---

## 3. OpenRouter Canlı Katalog Sorgusu ve Seçilen Sabit Model ID'leri

Public `GET https://openrouter.ai/api/v1/models` üzerinden canlı sorgulanan **491** model içinde **18 ücretsiz** model tespit edilmiştir. `structured_outputs=true` destekli adaylar:

| Model ID (Sabit) | Context Window | Structured Outputs | Vision | Kullanım Rolü |
|---|---:|---|---|---|
| `z-ai/glm-5.3:free` | `1,048,576` | Evet | Hayır | **Generator 1** (teknik metin çıkarımı) |
| `nvidia/nemotron-3.5-super-vl:free` | `1,000,000` | Evet | **Evet** | **Judge / Multimodal Generator 2** |
| `prime-intellect/intellect-4:free` | `1,048,576` | Evet | Hayır | Alternatif sabit ücretsiz generator |
| `particle-ai/particle-1:free` | `1,048,576` | Evet | **Evet** | Alternatif sabit ücretsiz multimodal model |
| `liquid/lfm-3-1.7b:free` | `262,144` | Evet | Hayır | Hafif/hızlı doğrulama adayı |
| `openrouter/free` | `200,000` | Evet | Evet | **Yalnızca smoke test** (`allow_router_model=True` zorunlu) |

**Canlı API Durumu (`BLOCKED`):** Yerel `.env` dosyasında `OPENROUTER_API_KEY` tanımlı değildir. Canlı OpenRouter deneyini başlatmak için yalnızca yerel (Git tarafından yoksayılan) `.env` dosyasına `OPENROUTER_API_KEY=<anahtarınız>` eklemeniz yeterlidir. Ücretli modellere otomatik geçiş ve sessiz fallback kod seviyesinde engellenmiştir (`allow_paid_models=False`, `allow_fallbacks=False`).

---

## 4. Yerel Trace ve Span Örnekleri

Depolama dizini: `storage/eval_traces/eval-dev-edd-v1/` (`24` trace, `392` span).

Örnek `TraceSummary` (`traces.jsonl`):
```json
{"trace_id": "tr-f0a8172093434aa6", "experiment_id": "eval-dev-edd-v1-red", "case_id": "CASE-DEV-01", "repetition": 1, "evaluation_mode": "end_to_end", "duration_ms": 22.568, "status": "failed", "span_count": 17, "total_tokens": 0, "estimated_cost_usd": 0.0}
```
Her span `trace_id`, `span_id`, `parent_span_id`, `workflow_node`, `operation`, `case_id`, `experiment_id`, `repetition`, `attempt_number`, `input_hash`, `output_hash`, `model_id`, `actual_provider`, `prompt_version`, `configuration_fingerprint`, `token_usage`, `status`, `error_type` ve `sanitized_error_message` alanlarını taşır.

---

## 5. Node Bazlı EDD (RED → GREEN), Hata Yayılımı ve Kota Tahmini

- **Deney Öncesi Kota Hesabı (`4 vaka × 2 generator × 3 tekrar`):** Nominal **`96`** API çağrısı; retry + repair dahil üst sınır **`216`** API çağrısı.
- **Offline Mock EDD Karşılaştırması** (*Not: Bu sonuçlar mock generator/judge ile altyapı doğrulamasıdır, gerçek LLM kalitesi değildir*):

| Workflow Node | RED (Önce) | GREEN (Sonra) | Delta | Hata Yayılımı Analizi |
|---|---:|---:|---:|---|
| `technical_extraction` | `0.25` (`3/12`) | `1.00` (`12/12`) | `+0.75` | RED fazında `root_cause_error` (eksik unsur çıkarımı) |
| `claim_assembly` | `0.00` (`0/12`) | `1.00` (`12/12`) | `+1.00` | RED fazında izole testte `pass` → **`propagated_upstream_error`** (bağımsız model hatası sayılmadı) |

- **Adversarial Judge Kalibrasyonu:** `4/4` (`1.00`) — `CAL-01-GOOD` (`pass`), `CAL-02-HALLUCINATED-LASER` (`fail`), `CAL-03-FABRICATED-TEMP` (`fail`), `CAL-04-NEGATED-FUNCTION` (`fail`).

---

## 6. Kontrollü RAG Ablation Sonuçları (Sentetik Açık Corpus)

Corpus temsili ve sorgu tasarımı değişkenleri birbirinden ayrı tutularak **10** kontrollü ablation koşusu çalıştırılmıştır:

| Eksen | Corpus Temsili | Sorgu Varyasyonu | Coverage | Recall@5 | MRR | nDCG@5 |
|---|---|---|---:|---:|---:|---:|
| `corpus_representation` | **A** (`DEFINITION_ONLY`) | `element_function` | `1.00` | `1.00` | `0.7778` | `0.8333` |
| `corpus_representation` | **B** (`NAME_DEFINITION`) | `element_function` | `1.00` | `1.00` | `1.0000` | `1.0000` |
| `corpus_representation` | **C** (`CONTEXTUAL`) | `element_function` | `1.00` | `1.00` | `1.0000` | `1.0000` |
| `query_variation` (7 varyasyon) | **B** (`NAME_DEFINITION`) | `element_name` .. `combined_context` | `1.00` | `1.00` | `1.0000` | `1.0000` |

---

## 7. Otomatik Excel Raporu ve Gerçek Test Çıktıları

- **Üretilen Excel Raporu:** `docs/experiments/dev_evaluation_report.xlsx`
  - **10 Worksheet:** `Experiment Summary`, `Traces`, `Spans`, `Node Metrics` (+ Node Error Rates grafiği), `Error Analysis`, `Judge Results`, `Retrieval Results` (gerçek 9'lu yerel BM25/Dense/Hybrid × A/B/C sonuçları dahil), `Ablation Results` (+ Recall@5 & MRR grafiği), `Model Comparison` (+ Evidence Correctness grafiği), `Before After Comparison`.
- **Yeni Kabul Testleri (`tests/integration/test_dev_evaluation_framework.py`):** **`5 passed`** (`0.17 s`).
- **Genel Regresyon (`RUN_EMBEDDING_TESTS=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):** **`901 passed, 0 failed, 252 skipped`** (`63.98 s`, toplam `1153` test = `1148` baseline + `5` yeni test).
- **Ruff Linter (`uv run ruff check .`):** **`All checks passed!`**.

---

## 8. Bilinen Sınırlamalar ve Sonraki Adım
1. **OpenRouter Canlı Deneyi (`BLOCKED`):** Yerel `.env` dosyasında `OPENROUTER_API_KEY` tanımlandığında `scripts/run_dev_evaluation_suite.py` üzerinden sabit ücretsiz modellerle (`z-ai/glm-5.3:free`, `nvidia/nemotron-3.5-super-vl:free`) yalnızca sentetik vakalar üzerinde canlı deney çalıştırılabilir.
2. **PostgreSQL Integration Testleri (`BLOCKED` — Geçici):** Host yeniden başlatımı sonrası Docker Desktop servisi kapalı olduğundan 252 PostgreSQL testi bu çalıştırmada atlanmıştır; Docker Desktop açıldığında `RUN_POSTGRES_TESTS=1` ile `1153/1153` tam regresyon doğrulanabilir.
3. **Uzman Altın Etiketleri:** `dev-eval-v1.0` referansları sentetik geliştirme referanslarıdır (`synthetic_dev_reference_not_expert_approved`); bilimsel nihai yayın metrikleri için patent uzmanı onaylı altın veri seti gereklidir.
