# PAKET 11 — Dependency Tracking ve Selective Recompute

## 1. Gereksinimler ve Mimari Kararlar
- Bağımlılık grafiği tam zinciri kapsayacak şekilde genişletildi:
  `source:* -> el:* -> query:* -> term:* -> prior_art:active -> strategy:active -> claim_draft:active -> spec_section:* -> specification:active`
- Özellik değişimi, unsur reddi, uzman Q&A cevabı, terminoloji güncellemesi ve yeni kaynak sürümü yalnızca etkilenen alt düğümleri stale işaretler; ilgisiz unsurların retrieval ve terminoloji kayıtları korunur.
- `workspace.recompute_events` tablosu her yeniden hesaplama tetikleyicisi için `changed_node_keys`, `stale_node_keys`, `before_summary` ve `after_summary` farklarını kalıcı olarak saklar ve uzman arayüzünde gösterir.

## 2. Veritabanı & Değişen Dosyalar
- `deploy/migrations/013_full_architecture_workspace.sql` (`workspace.recompute_events`)
- `apps/api/src/patent_api/repositories/project_repository.py`
- `apps/api/src/patent_api/main.py`
