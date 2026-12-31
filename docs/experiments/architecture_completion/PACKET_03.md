# PAKET 3 — Buluşun Eksiksiz Teknik Bilgi Modeli

## 1. Gereksinimler ve Mimari Kararlar
- Universal Element Model + Typed Properties + Controlled Vocabulary + Category Profiles + Qualified Technical Propositions yaklaşımı korundu ve gerçek çıkarım akışına entegre edildi.
- `TechnicalKnowledgeSnapshot` içine `technical_field`, `operating_principle`, `process_steps` ve `alternatives` alanları eklendi.
- `TechnicalExtractionAgent` (`packages/agents/extraction.py`) artık `ExtractedTypedProperty` (`property_type`, `numeric_value`, `unit`, `condition`) ile gerçek `TypedProperty` ve `TechnicalQuantity` kayıtları üretir.
- `KnowledgeBasis` (CGK vs Case-Specific), `EpistemicStatus` (Verified / Unverified / Unknown / Negated / Conflicting), `ExpertDecisionStatus` ve `FreshnessStatus` eksenleri birbirinden tamamen ayrı korunur.

## 2. Değişen Dosyalar
- `packages/knowledge/representation.py`
- `packages/agents/extraction.py`
- `packages/knowledge/reconciliation.py`
