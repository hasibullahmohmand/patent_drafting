# Paket E — Gerçek LLM Entegrasyonu

**Durum**: `PARTIAL`

1. **İlgili DEV aşamaları**: DEV-024–DEV-026, DEV-039
2. **Başlangıçta tespit edilen gerçek eksikler**: `ExternalAPIAdapterBoundary` yalnızca `ModelError` fırlatan bir taslaktı; gerçek HTTP taşıyıcısı, JSON Schema, 429 retry/backoff ve token kullanım kaydı yoktu.
3. **Yapılan düzeltmeler**: `httpx` tabanlı gerçek `OpenAILLMProvider` (JSON Schema + local OpenAI-compatible desteği) ve `AnthropicLLMProvider` (Messages API) implemente edildi; timeout, sınırlı retry + üstel backoff, 429 yönetimi, `LLMUsage` token kaydı ve `GovernanceService` zorlaması eklendi.
4. **Oluşturulan ve değiştirilen dosyalar**: `packages/models/llm_gateway.py`, `packages/pyproject.toml` (`httpx>=0.27,<1`)
5. **Eklenen migration'lar**: Yok.
6. **Mimari kararlar**: Harici API çağrıları yalnızca `GovernanceService` onayıyla izinli/sentetik veride çalışır; `RESTRICTED` veri kesin engellenir.
7. **Eklenen testler ve test senaryoları**: `test_real_openai_and_anthropic_adapters_via_mock_http_transport`
8. **Gerçekten çalıştırılan komutlar**: `uv run --all-packages --group embedding python -m pytest apps/api/tests/test_api_and_worker.py -v`
9. **Gerçek test sonuçları ve çıkış kodları**: PASSED (exit code 0; `httpx.MockTransport` ile 429 retry, usage ve RESTRICTED blokajı doğrulandı).
10. **Güvenlik ve veri bütünlüğü kontrolleri**: API key'ler ortam değişkeninden okunur ve loglanmaz.
11. **Kabul kriterlerinin sonucu**: Adapter implementasyonu ve mock HTTP transport doğrulaması tamamlandı.
12. **Tamamlanmamış işler ve nedenleri**: Canlı OpenAI/Anthropic API anahtarı ile gerçek kalite ölçümü harici girdi bekler (`BLOCKED_EXTERNAL_INPUT`).
