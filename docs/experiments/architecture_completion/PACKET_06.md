# PAKET 6 — Önceki Teknik ve Araştırma Raporu Analizi

## 1. Gereksinimler ve Mimari Kararlar
- Kurumsal terminoloji RAG akışından tamamen ayrı bir önceki teknik analiz modülü (`packages/drafting/prior_art.py`) oluşturuldu.
- `PriorArtElement` (`is_current_invention_fact: False`), `FeatureComparisonRow` (`similar` / `different` / `uncertain` / `unproven`), `DistinguishingFeatureCandidate` ve `PriorArtComparisonReport` modelleri tanımlandı.
- `PriorArtAnalysisService.analyze()` referans/araştırma raporu span'larını mevcut buluşun doğrulanmış unsurlarıyla karşılaştırır, ayırt edici özellik adaylarını kanıtlarıyla sunar ve hukuki yenilik/patentlenebilirlik kararı üretmez (`legal_disclaimer`).
- Onaylı raporun `to_protection_targets()` metodu, ayırt edici özellik adaylarını koruma stratejisine aktarır.

## 2. Veritabanı & Değişen Dosyalar
- `packages/drafting/prior_art.py`
- `deploy/migrations/013_full_architecture_workspace.sql` (`workspace.prior_art_analyses`)
- API & Frontend bağlantısı: `POST/GET /projects/{project_key}/prior-art`, `POST /projects/{project_key}/prior-art/{id}/approve` (Paket 13–14).
