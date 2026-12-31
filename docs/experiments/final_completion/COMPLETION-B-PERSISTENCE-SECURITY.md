# Paket B — Kalıcı Proje Yönetimi ve Güvenlik

**Durum**: `COMPLETED_VERIFIED`

1. **İlgili DEV aşamaları**: DEV-018–DEV-020
2. **Başlangıçta tespit edilen gerçek eksikler**: `PatentApiApplication._projects` in-memory tutuyordu; ham `X-Actor-Id` header'ı kimlik doğrulama olmadan güveniliyordu; projeler arası composite FK ve parsed/retrieval/checkpoint tabloları eksikti.
3. **Yapılan düzeltmeler**: In-memory proje deposu tamamen kaldırılarak `PersistentWorkspaceService` + `PostgresProjectRepository` kuruldu; `AuthBoundary` (`token` vs `dev_single_user`) eklendi ve ham `X-Actor-Id` sahteciliği HTTP 401 ile engellendi; `011_workspace_integrity_and_checkpoints.sql` eklendi.
4. **Oluşturulan ve değiştirilen dosyalar**: `deploy/migrations/011_workspace_integrity_and_checkpoints.sql`, `apps/api/src/patent_api/auth.py`, `apps/api/src/patent_api/repositories/project_repository.py`, `apps/api/src/patent_api/main.py`
5. **Eklenen migration'lar**: `011_workspace_integrity_and_checkpoints.sql` (001–010 değiştirilmedi).
6. **Mimari kararlar**: Composite unique `(id, project_id)` ve composite FK'ler ile çapraz proje sızıntısı SQL seviyesinde engellendi.
7. **Eklenen testler ve test senaryoları**: `test_auth_boundary_rejects_spoofed_unauthenticated_requests`, `test_fastapi_http_e2e_persistence_across_restart_and_auth`
8. **Gerçekten çalıştırılan komutlar**: `RUN_POSTGRES_TESTS=1 uv run --all-packages --group embedding python -m pytest tests/integration/test_postgres_fastapi_and_worker.py -v`
9. **Gerçek test sonuçları ve çıkış kodları**: PASSED (exit code 0); API restart sonrası tüm proje verilerinin korunduğu doğrulandı.
10. **Güvenlik ve veri bütünlüğü kontrolleri**: Audit log kalıcı; gizli belge metni/parola/token loglanmaz.
11. **Kabul kriterlerinin sonucu**: Tüm Paket B kabul kriterleri doğrulandı.
12. **Tamamlanmamış işler ve nedenleri**: Yok.
