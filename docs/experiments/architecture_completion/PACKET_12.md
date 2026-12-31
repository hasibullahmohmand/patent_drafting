# PAKET 12 — Model Gateway ve Gerçek Model Çalışma Modları

## 1. Gereksinimler ve Mimari Kararlar
- `resolve_configured_llm_provider_key()` (`packages/models/llm_gateway.py`) `PATENT_LLM_PROVIDER` (`mock` | `openai` | `anthropic` | `local_openai`) değerini uygulama başlangıcında açıkça okur; sessiz provider fallback yapmaz.
- `LocalOpenAICompatibleLLMProvider` (RTX 4060 8 GB VRAM / 16 GB RAM veya Colab uzak GPU uyumlu `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, `LOCAL_LLM_DEVICE`) eklendi.
- `GET /system/runtime` endpoint'i aktif LLM sağlayıcısını, locality modunu (`mock` / `local` / `external_api`), model kimliğini ve embedding runtime durumunu şeffaf biçimde raporlar.
- `GovernanceService.enforce_model_policy()` restricted/unknown kurumsal veya buluş verilerinin açık yetkilendirme olmadan dış API'ye gitmesini engeller.

## 2. Değişen Dosyalar
- `packages/models/llm_gateway.py`
- `apps/api/src/patent_api/main.py`
