# PAKET 13 — Durable Worker ve Frontend Entegrasyonu

## 1. Gereksinimler ve Mimari Kararlar
- `apps/api/src/patent_api/worker_cli.py` içine 7 gerçek iş handler'ı bağlandı:
  `noop_health`, `technical_extraction`, `corporate_retrieval`, `claim_assembly`, `visual_analysis`, `prior_art_analysis`, `specification_generation`.
- `PostgresJobWorker` (`apps/api/src/patent_api/worker.py`) lease + arka plan heartbeat + monotonic `fencing_token` + `input_version` doğrulaması (hem execution öncesi hem domain mutation/publish öncesi) uygular.
- `POST/GET /projects/{project_key}/jobs` API endpoint'leri ve frontend'de canlı job durumu görüntüleme/yenileme eklendi.
- Windows tek komut başlatma/durdurma scriptleri (`scripts/start_app.ps1`, `scripts/stop_app.ps1`) ve restart sonrası devamlılık doğrulandı.

## 2. Değişen Dosyalar
- `apps/api/src/patent_api/worker.py`
- `apps/api/src/patent_api/worker_cli.py`
- `apps/api/src/patent_api/main.py`
- `scripts/start_app.ps1`, `scripts/stop_app.ps1`
