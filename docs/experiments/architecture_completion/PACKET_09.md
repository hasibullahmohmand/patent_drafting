# PAKET 9 — Güçlü Doğrulama ve Critic Mekanizması

## 1. Gereksinimler ve Mimari Kararlar
- `packages/validation/claim_validator.py` deterministik doğrulayıcısı kök/ek eşleştirmesinin ötesine taşındı:
  - `UNSUPPORTED_MODULE_TECHNICAL_FEATURE`: Onaylı teknik analizde bulunmayan yeni teknik terimleri (ör. `"lazer modülü"`, kanıtsız `"hassas"` niteleyicisi) reddeder.
  - `UNSUPPORTED_NUMERIC_VALUE_OR_UNIT`: Onaylı `TechnicalQuantity` / `TypedProperty` / kanıt metninde yer almayan sayısal değer ve birimleri (`150 °C`, `0.01 mm`, `50 bar`, `±0.5%`) reddeder; geçerli referans numaralarını (`(10)`) korur.
  - `NEGATED_FACT_MISUSE`: `EpistemicStatus.NEGATED` olarak işaretli önermelerin olumlu istem özelliği olarak kullanımını engeller.
  - `CLAIM_NOT_SUPPORTED_BY_SPECIFICATION`: `SpecificationConsistencyValidator` tarifnamede desteklenmeyen istem unsurlarını reddeder.
- `CriticSuggestion` içine `rationale` ve `evidence_refs` eklendi; `requires_expert_review: True` ve `source: "llm_critic"` korundu.

## 2. Değişen Dosyalar
- `packages/validation/claim_validator.py`
- `packages/drafting/specification.py`
