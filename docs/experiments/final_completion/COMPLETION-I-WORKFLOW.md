# Paket I — Gerçek LangGraph ve Selective Recompute

**Durum**: `COMPLETED_VERIFIED`

1. **İlgili DEV aşamaları**: DEV-040–DEV-042
2. **Başlangıçta tespit edilen gerçek eksikler**: Önceki `PatentDraftingWorkflow` yalnızca basit aşama sayacıydı ve `langgraph` kurulu değildi; `DependencyTracker` bilinmeyen upstream ve sürüm çakışmalarını engellemiyordu.
3. **Yapılan düzeltmeler**: Gerçek `langgraph.graph.StateGraph` + `MemorySaver` (`build_patent_drafting_graph`) ve PostgreSQL `workspace.workflow_checkpoints` kalıcılığı eklendi; HITL kapıları ham boolean yerine authoritative onay alanlarını kontrol eder; `DependencyTracker` döngü, bilinmeyen upstream ve eski sürümle yeniden yayınlamayı (`expected_upstream_versions`) reddeder.
4. **Oluşturulan ve değiştirilen dosyalar**: `packages/graphs/workflow.py`, `packages/pyproject.toml` (`langgraph>=0.3,<1`)
5. **Eklenen migration'lar**: `011_workspace_integrity_and_checkpoints.sql` (`workspace.workflow_checkpoints`)
6. **Mimari kararlar**: Domain tabloları authoritative kalır; checkpoint restart sonrası kaldığı aşamadan devam etmeyi sağlar.
7. **Eklenen testler ve test senaryoları**: `test_multi_independent_claims_unapproved_gates_and_langgraph_recompute`, `test_fastapi_http_e2e_persistence_across_restart_and_auth`
8. **Gerçekten çalıştırılan komutlar**: `RUN_POSTGRES_TESTS=1 uv run --all-packages --group embedding python -m pytest apps/api/tests/test_api_and_worker.py tests/integration/test_postgres_fastapi_and_worker.py -v`
9. **Gerçek test sonuçları ve çıkış kodları**: PASSED (exit code 0).
10. **Güvenlik ve veri bütünlüğü kontrolleri**: Geç gelen eski recompute sonuçları güncel sürüm üzerine yazamaz.
11. **Kabul kriterlerinin sonucu**: Tüm Paket I kabul kriterleri doğrulandı.
12. **Tamamlanmamış işler ve nedenleri**: Yok.
